"""``join_branch_layouts``: a buffer that comes out of an ``scf.if`` keeps the strides its
branches agree in.

One-shot bufferization gives the result a layout with no known stride in any dim if the
branches yield buffers of different layouts, as a slice of a tensor and a buffer of its
own. Both are contiguous along the innermost dim, as a rule, but the buffer is then read
and copied element by element. Partial tiles come out of such branches, and the parts of a
padded tile, whole tiles too if the last one is partial.

Matched exactly: an ``scf.if`` result of strided layout, of which both branches yield
buffers of strided layout, through a ``memref.cast`` or not, that have a stride or the
offset in common that the result doesn't have. The result and the casts get these; behind
the ``scf.if`` it's cast to the type it had, which canonicalization folds into its uses
where they take the better one. Inner ones come first.

All others are unchanged, and buffers of static size that are only read by smaller vectors
(a padded part of a tile and the register tiles of an elementwise op). With a known
stride, LLVM forwards the vector written there to the reads and takes it apart by lanes,
which costs more than the reads by elements, which it combines again."""

import math

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import memref
from mlir.dialects import scf
from mlir.dialects import transform
from mlir.dialects import vector
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import opview
from .utils import payload_ops


def _before_cast(value: ir.Value) -> ir.Value:
    if isinstance(value, ir.OpResult) and value.owner.name == "memref.cast":
        return value.owner.operands[0]
    return value


def _layout(value: ir.Value) -> list[int] | None:
    """The strides of ``value`` and its offset, if it's a buffer of strided layout."""
    if not isinstance(value.type, ir.MemRefType):
        return None
    try:
        strides, offset = ir.MemRefType(value.type).get_strides_and_offset()
    except (RuntimeError, ValueError):
        return None
    return [*strides, offset]


def _joined_type(result: ir.Value, yielded: list[ir.Value]) -> ir.MemRefType | None:
    """The type of ``result`` with what the layouts of ``yielded`` have in common, if it
    doesn't have that."""
    layouts = [_layout(value) for value in (result, *yielded)]
    if None in layouts or len({len(layout) for layout in layouts}) != 1:
        return None
    dynamic = ir.ShapedType.get_dynamic_stride_or_offset()
    joined = [
        size if all(size == other for other in others) else dynamic
        for size, *others in zip(*layouts[1:], strict=True)
    ]
    if joined == layouts[0]:
        return None
    old = ir.MemRefType(result.type)
    layout = ir.StridedLayoutAttr.get(joined[-1], joined[:-1])
    return ir.MemRefType.get(old.shape, old.element_type, layout, old.memory_space)


def _is_read_in_pieces(buffer: ir.Value) -> bool:
    """Whether ``buffer`` is of static size and only read, by vectors smaller than it."""
    shape = ir.MemRefType(buffer.type).shape
    if ir.ShapedType.get_dynamic_size() in shape:
        return False
    reads = [opview(use.owner) for use in buffer.uses]
    return bool(reads) and all(
        isinstance(read, vector.TransferReadOp)
        and math.prod(ir.VectorType(read.result.type).shape) < math.prod(shape)
        for read in reads
    )


def _join(branch: scf.IfOp) -> None:
    if not all(len(region.blocks) for region in branch.regions):
        return
    yields = [
        list(region.blocks[0].operations)[-1].operation for region in branch.regions
    ]
    for index, result in enumerate(branch.results):
        yielded = [_before_cast(terminator.operands[index]) for terminator in yields]
        old, new = result.type, _joined_type(result, yielded)
        if new is None or _is_read_in_pieces(result):
            continue
        for terminator, value in zip(yields, yielded, strict=True):
            with ir.InsertionPoint(terminator), branch.location:
                terminator.operands[index] = (
                    value if value.type == new else memref.cast(new, value)
                )
        uses = [(use.owner.operation, use.operand_number) for use in result.uses]
        result.set_type(new)
        with ir.InsertionPoint.after(branch.operation), branch.location:
            cast = memref.cast(old, result)
        for user, operand in uses:
            user.operands[operand] = cast


@transform_op(modifies_payload=True)
class JoinBranchLayoutsOp(HelionTransformDialect.Operation, name="join_branch_layouts"):
    """Give the buffers that come out of the target's ``scf.if`` ops the strides both
    branches have (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "JoinBranchLayoutsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        # In pre-order, an op comes before those in it.
        for branch in reversed(payload_ops(state, op.target, scf.IfOp)):
            _join(branch)
        return DiagnosedSilenceableFailure.Success


def join_branch_layouts(target: ir.Value) -> JoinBranchLayoutsOp:
    """snake_case wrapper to create a JoinBranchLayoutsOp."""
    return JoinBranchLayoutsOp(target=target)
