"""``slice_regions``: a store into a forall iteration's region takes its tile from the region.

An ``scf.forall`` iteration takes its region of a shared output ``R = extract_slice
%shared[o]`` and stores a tile into it: the tile's destination is a slice of the region
(``extract_slice R[i]``), written (``vector.transfer_write``, ``tensor.insert_slice``,
a linalg init) and inserted back (``insert_slice ... into R[i]``). Merging consecutive
slices (``merge_consecutive_insert_extract_slice``) turns the destination into a slice
of the shared argument itself, ``extract_slice %shared[o + i]``: the same elements, but
one-shot bufferization then sees a write into the shared buffer and a later insert into
the region, which aliases it, and copies the whole region in and back. For a region the
iterations share (Helion's rule), that write-back undoes the others' stores; for an
owned one, it is a copy per iteration.

Matched exactly: in a forall's body, an ``insert_slice V into R[i]`` (unit strides)
where ``R`` is an ``extract_slice`` of one of the forall's shared arguments in its body
(unit strides, of the argument's rank), and ``V``'s chain of destination writes starts
at ``X = extract_slice %shared[x]`` (unit strides, the insert's sizes) with ``x = o + i``
in every dim (one of the two a static 0, the other the same value); the chain may run
through ``scf.for`` results (a tile carried and written in a loop). ``X`` becomes
``extract_slice R[i]``, built from ``X``'s own offsets and sizes, if ``R`` comes
before ``X``. Others are unchanged: other offsets, strides or sizes, a chain through
other ops, a region made after the tile."""

from itertools import starmap

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import scf
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import is_linalg
from .utils import payload_ops

_DYNAMIC = ir.ShapedType.get_dynamic_size()


def _operation(op: object) -> ir.Operation:
    return getattr(op, "operation", op)


def _mixed(op: ir.Operation, name: str, first: int) -> tuple[list[object], int]:
    """``op``'s static ``name`` list with its dynamic entries as their SSA values (they
    start at operand ``first``); the operand after them."""
    static_values = list(ir.DenseI64ArrayAttr(op.attributes[f"static_{name}"]))
    mixed: list[object] = []
    for value in static_values:
        if value == _DYNAMIC:
            mixed.append(op.operands[first])
            first += 1
        else:
            mixed.append(value)
    return mixed, first


def slice_parts(op: ir.Operation, source_operands: int) -> tuple[list, list, list]:
    """Offsets, sizes and strides of an ``extract_slice``/``insert_slice``."""
    offsets, at = _mixed(op, "offsets", source_operands)
    sizes, at = _mixed(op, "sizes", at)
    strides, _ = _mixed(op, "strides", at)
    return offsets, sizes, strides


def same_offset(a: object, b: object) -> bool:
    """Whether two offsets are equal: static, one SSA value, or two ``affine.apply``
    of one map on the same operands."""
    if isinstance(a, int) or isinstance(b, int):
        return a == b
    if a == b:
        return True
    if not (isinstance(a, ir.OpResult) and isinstance(b, ir.OpResult)):
        return False
    op_a, op_b = _operation(a.owner), _operation(b.owner)
    return (
        op_a.name == op_b.name == "affine.apply"
        and str(op_a.attributes["map"]) == str(op_b.attributes["map"])
        and list(op_a.operands) == list(op_b.operands)
    )


def _destination(op: ir.Operation) -> int | None:
    if op.name in ("tensor.insert_slice", "vector.transfer_write", "tensor.insert"):
        return 1
    if is_linalg(op) and len(op.results) == 1:
        return len(op.operands) - 1
    return None


def _chain_start(value: ir.Value) -> ir.Operation | None:
    """The ``extract_slice`` the chain of destination writes making ``value`` starts
    at, or ``None``."""
    for _ in range(1000):
        if not isinstance(value, ir.OpResult):
            return None
        op = _operation(value.owner)
        if op.name == "tensor.extract_slice":
            return op
        if op.name == "scf.for":  # a tile carried and written in a loop
            value = op.operands[3 + ir.OpResult(value).result_number]
            continue
        index = _destination(op)
        if index is None:
            return None
        value = op.operands[index]
    return None


def _before(region: ir.Operation, op: ir.Operation, forall: ir.Operation) -> bool:
    """Whether ``region``, an op of ``forall``'s body, comes before ``op`` (or the
    body op holding it), so its result dominates ``op``."""
    while op.parent is not None and _operation(op.parent) != forall:
        op = _operation(op.parent)
    for candidate in forall.regions[0].blocks[0].operations:
        candidate = _operation(candidate)
        if candidate == region:
            return True
        if candidate == op:
            return False
    return False


def _rewire(forall: ir.Operation) -> bool:
    body = forall.regions[0].blocks[0]
    shared = list(body.arguments)[len(body.arguments) - len(forall.results) :]
    regions = {}
    for op in body.operations:
        op = _operation(op)
        if op.name == "tensor.extract_slice" and any(
            op.operands[0] == s for s in shared
        ):
            offsets, sizes, strides = slice_parts(op, 1)
            rank = ir.RankedTensorType(op.operands[0].type).rank
            if all(s == 1 for s in strides) and len(offsets) == rank:
                regions[op] = offsets
    changed = False
    inserts: list[ir.Operation] = []

    def visit(visited: ir.Operation) -> ir.WalkResult:
        if visited.name == "tensor.insert_slice":
            inserts.append(visited)
        return ir.WalkResult.ADVANCE

    forall.walk(visit)
    for insert in inserts:
        dest = insert.operands[1]
        if not isinstance(dest, ir.OpResult):
            continue
        region = next((r for r in regions if r.results[0] == dest), None)
        if region is None:
            continue
        start = _chain_start(insert.operands[0])
        if start is None or start.operands[0] != region.operands[0]:
            continue
        i_offsets, i_sizes, i_strides = slice_parts(insert, 2)
        x_offsets, x_sizes, x_strides = slice_parts(start, 1)
        if any(s != 1 for s in (*i_strides, *x_strides)):
            continue
        if len(x_offsets) != len(i_offsets) or not all(
            starmap(same_offset, zip(x_sizes, i_sizes, strict=True))
        ):
            continue
        matches = all(
            (o == 0 and same_offset(x, i)) or (i == 0 and same_offset(x, o))
            for x, o, i in zip(x_offsets, regions[region], i_offsets, strict=True)
        )
        if not matches:
            continue
        if not _before(region, start, forall):
            continue
        # From X's own values, which dominate X: x where the region's offset is 0
        # (x = i), 0 where the insert's is (x = o); X's sizes.
        offsets = [
            x if o == 0 else 0 for x, o in zip(x_offsets, regions[region], strict=True)
        ]
        with ir.InsertionPoint(start), start.location:
            replacement = tensor.ExtractSliceOp(
                start.results[0].type,
                region.results[0],
                [v for v in offsets if not isinstance(v, int)],
                [v for v in x_sizes if not isinstance(v, int)],
                [],
                [v if isinstance(v, int) else _DYNAMIC for v in offsets],
                [v if isinstance(v, int) else _DYNAMIC for v in x_sizes],
                [1] * len(offsets),
            )
        start.results[0].replace_all_uses_with(replacement.result)
        start.erase()
        changed = True
    return changed


@transform_op(modifies_payload=True)
class SliceRegionsOp(HelionTransformDialect.Operation, name="slice_regions"):
    """Take a store's tile from its forall iteration's region (see the module
    docstring); return the foralls it changed."""

    target: ext.Operand[transform.AnyOpType]
    updated: ext.Result[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SliceRegionsOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        foralls = payload_ops(state, op.target, scf.ForallOp)
        results.set_ops(op.updated, [f for f in foralls if _rewire(f.operation)])
        return DiagnosedSilenceableFailure.Success


def slice_regions(target: ir.Value) -> ir.Value:
    """snake_case wrapper to create a SliceRegionsOp; the foralls it changed."""
    return SliceRegionsOp(target=target, updated=transform.AnyOpType.get()).updated
