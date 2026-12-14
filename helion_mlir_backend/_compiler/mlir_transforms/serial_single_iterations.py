"""``serial_single_iterations``: a parallel loop of runtime extent runs serially when
it has a single iteration.

A grid of static extent with one tile is folded away before OpenMP; one of runtime
extent (a token count) always starts its parallel region: thread wake-up and join
for a tile of work. The loop is versioned: when it has more than one iteration, the
parallel region as it was; else the same body in a serial ``scf.for`` nest on the
calling thread, with no call into the OpenMP runtime (its ``if`` clause would still
enter a serialized region). The versioning ``scf.if`` is marked (SERIAL_VERSION):
hoist_allocas takes the serial copy's small buffers to the function entry.
"""

from itertools import starmap

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import openmp as omp
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import has_clauses
from .utils import is_within
from .utils import payload_ops

# Marks the scf.if of a versioned loop: its else branch is the serial copy.
SERIAL_VERSION = "helion.serial_version"


def _constant(value: ir.Value) -> bool:
    owner = value.owner
    return not isinstance(owner, ir.Block) and owner.name in (
        "arith.constant",
        "llvm.mlir.constant",
    )


def _loop_nests(parallel: ir.Operation) -> list[ir.Operation] | None:
    """The ``omp.loop_nest`` ops of the region's ``omp.wsloop`` ops, if the region
    has only those and its terminator and the loops have no other clause."""
    blocks = list(parallel.regions[0].blocks)
    if len(blocks) != 1 or len(blocks[0].arguments):
        return None
    *loops, _ = [op.operation for op in blocks[0].operations]
    nests = [_loop_nest(op) if op.name == "omp.wsloop" else None for op in loops]
    return nests if nests and all(nest is not None for nest in nests) else None


def _loop_nest(wsloop: ir.Operation) -> ir.Operation | None:
    if has_clauses(wsloop):
        return None
    inner = [op.operation for op in wsloop.regions[0].blocks[0].operations]
    if len(inner) != 1 or inner[0].name != "omp.loop_nest":
        return None
    nest = inner[0]
    if "loop_inclusive" in nest.attributes or len(list(nest.regions[0].blocks)) != 1:
        return None
    return nest


def _bounds(nest: ir.Operation) -> list[tuple[ir.Value, ir.Value, ir.Value]]:
    """(lower, upper, step) of each dim."""
    values = list(nest.operands)
    rank = len(values) // 3
    return list(
        zip(values[:rank], values[rank : 2 * rank], values[2 * rank :], strict=True)
    )


@transform_op(modifies_payload=True)
class SerialSingleIterationsOp(
    HelionTransformDialect.Operation, name="serial_single_iterations"
):
    """Version each clause-free ``omp.parallel`` whose region is one
    ``omp.wsloop`` over runtime bounds (defined outside the region, not all
    constants), or several (``merge_parallel_regions``), and whose loop bodies
    are one block each: ``scf.if (some dim of a loop has more than one iteration)``
    the parallel region, else the bodies in serial ``scf.for`` nests. Other
    parallel ops, loops with clauses, and inclusive bounds are left as they are."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SerialSingleIterationsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for parallel in payload_ops(state, op.target, omp.ParallelOp):
            _serialize_single_iteration(parallel.operation)
        return DiagnosedSilenceableFailure.Success


def _serialize_single_iteration(parallel: ir.Operation) -> None:
    if has_clauses(parallel):
        return
    nests = _loop_nests(parallel)
    if nests is None:
        return
    values = [value for nest in nests for value in nest.operands]
    if any(is_within(value, parallel) for value in values):
        return
    if all(_constant(value) for value in values):
        return
    bounds = [dim for nest in nests for dim in _bounds(nest)]
    if len(nests) > 1 and any(starmap(_many, bounds)):
        return  # (never serial: no copy of the loops' bodies to fold away)
    location = parallel.location
    with ir.InsertionPoint(parallel), location:
        condition = None
        for lo, hi, st in bounds:
            # More than one iteration: hi - lo > st (steps are positive).
            span = arith.subi(hi, lo)
            many = arith.cmpi(arith.CmpIPredicate.sgt, span, st)
            condition = many if condition is None else arith.ori(condition, many)
        branch = scf.IfOp(condition, [], has_else=True)
        # hoist_allocas takes the serial branch's static buffers to the
        # function entry, where LLVM promotes them to registers.
        branch.operation.attributes[SERIAL_VERSION] = ir.UnitAttr.get()
    with ir.InsertionPoint(branch.then_block), location:
        parallel.clone()
        scf.YieldOp([])
    # The serial version: each loop's own body, moved into a scf.for nest.
    with ir.InsertionPoint(branch.else_block), location:
        last = scf.YieldOp([])
    for nest in nests:
        _serial_nest(nest, last, location)
    parallel.erase()


def _many(lower: ir.Value, upper: ir.Value, step: ir.Value) -> bool:
    """Whether a dim has more than one iteration whatever the runtime sizes."""
    if not all(_constant(value) for value in (lower, upper, step)):
        return False
    lo, hi, st = (
        ir.IntegerAttr(value.owner.attributes["value"]).value
        for value in (lower, upper, step)
    )
    return hi - lo > st


def _serial_nest(nest: ir.Operation, end: ir.OpView, location: ir.Location) -> None:
    """``nest``'s body, moved into a ``scf.for`` nest before ``end``."""
    body = nest.regions[0].blocks[0]
    ivs = []
    for lo, hi, st in _bounds(nest):
        with ir.InsertionPoint(end), location:
            loop = scf.ForOp(lo, hi, st)
        with ir.InsertionPoint(loop.body), location:
            end = scf.YieldOp([])
        ivs.append(loop.induction_variable)
    for arg, iv in zip(body.arguments, ivs, strict=True):
        arg.replace_all_uses_with(iv)
    for op in list(body.operations):
        if op.operation.name == "omp.yield":
            continue
        op.operation.move_before(end.operation)


def serial_single_iterations(target: ir.Value) -> SerialSingleIterationsOp:
    """snake_case wrapper to create a SerialSingleIterationsOp."""
    return SerialSingleIterationsOp(target=target)
