"""``check_programs_in_place``: refuse a parallel grid whose shared tensor was copied.

The top-level grid's iterations are independent programs (Helion's rule: no order
between them; only ``hl.barrier`` orders the grid). A tensor they all store into at
positions read from a tensor, or in ranges of a dim that inner tile loops split
disjointly per iteration, isn't owned by any iteration: each takes the whole of it
along the dims it doesn't own (an ``scf.forall`` ``shared_outs`` region) and writes its
elements in place, as Triton's programs do. That is only right while bufferization
keeps the region in place: an iteration that works on a copy of it and writes the copy
back restores the other iterations' elements with their old values, losing their
stores.

The lowering marks the entry arguments of such tensors with those dims
(``helion.programs_shared``; arguments survive bufferization and inlining, loop
attributes don't). There an iteration stores one element, a tile or its own range,
never the whole extent; its region spans the whole extent. This op
runs on the bufferized IR in the pipeline's order (after the cleanup that drops
bufferization's self-copies and after ``sink_copies_into_branches``), and refuses, for
every ``memref.copy`` at any depth of an ``scf.forall``:

- a destination it can't trace to a buffer (unknown counts as shared);
- a source and a destination both views of marked arguments: it reads and rewrites the
  others' elements;
- a destination view of a marked argument that spans the whole extent of one of its
  marked dims, or an extent not known there: the write-back of a region.

The kernel's own stores at positions read from a tensor span one position or a tile
there (a size bounded by a constant, ``affine.min``), so a state row loaded, carried
and stored back passes. Views are followed through ``memref.subview`` (rank-reducing
ones too), casts, loop-carried buffers and both branches of an ``scf.if``, which must
agree; reshapes keep the root but lose the extents. An exception can't leave a
transform op (the interpreter takes the op as applied): the refusal is recorded on the
module, and the compile raises it (``execution._raise_refusal``); ``compile_kernel``
then compiles the grid in order.

What the check relies on: one-shot bufferization writes a copy back with
``memref.copy`` (lighthouse's ``bufferization.yaml`` sets no ``memcpy_op``), and the
passes that lower copies to loops or vectors run after the check; a write-back by
``vector.transfer_write``, ``linalg.copy`` or ``linalg.generic`` isn't checked. A copy
bounded by a constant at positions read from a tensor passes even if it spans more
than one iteration's positions (a tile of rows): bufferization copies back only the
slice an iteration wrote, and a valid kernel writes no other program's positions (a
masked store keeps the grid in order)."""

import dataclasses

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import func
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops

MARK = "helion.programs_shared"
REFUSAL = "helion.programs_refusal"


class ProgramsCopyError(RuntimeError):
    """A tensor the grid's iterations share was copied: their stores would be lost."""


def _operation(op: object) -> ir.Operation:
    return getattr(op, "operation", op)


_DYNAMIC = ir.ShapedType.get_dynamic_size()
_RESHAPES = (
    "memref.collapse_shape",
    "memref.expand_shape",
    "memref.reinterpret_cast",
    "memref.transpose",
)
"""Views whose dims the check doesn't map back (their extents count as unknown)."""


@dataclasses.dataclass(frozen=True)
class _View:
    """A view of a buffer: its root (an entry argument, an allocation, or ``None``
    if it can't be traced) and, for each of the view's dims, the root dim it spans
    and its extent there (``None``: not known)."""

    root: object
    dims: list[tuple[int, int | None]] | None


_UNKNOWN = _View(None, None)


def _bound(value: ir.Value) -> int | None:
    """A static upper bound of index ``value``: a constant, or an ``affine.min`` with
    a constant result (a tile's size, clamped to what is left)."""
    if isinstance(value, ir.OpResult):
        op = _operation(value.owner)
        if op.name == "arith.constant":
            return ir.IntegerAttr(op.attributes["value"]).value
        if op.name == "affine.min":
            amap = ir.AffineMapAttr(op.attributes["map"]).value
            constants = []
            for expr in amap.results:
                try:
                    constants.append(ir.AffineConstantExpr(expr).value)
                except ValueError:  # not a constant
                    continue
            return min(constants) if constants else None
    return None


def _subview(op: ir.Operation, source: _View) -> _View:
    """``source`` narrowed by ``memref.subview`` ``op`` (a rank-reducing one drops
    unit dims)."""
    if source.dims is None:
        return _View(source.root, None)
    sizes = list(ir.DenseI64ArrayAttr(op.attributes["static_sizes"]))
    offsets = list(ir.DenseI64ArrayAttr(op.attributes["static_offsets"]))
    # Operands: the source, then the dynamic offsets, sizes and strides.
    first = 1 + sum(1 for offset in offsets if offset == _DYNAMIC)
    dynamic = iter(list(op.operands)[first:])
    narrowed = []
    for (root_dim, old), size in zip(source.dims, sizes, strict=True):
        extent = _bound(next(dynamic)) if size == _DYNAMIC else size
        if extent is not None and old is not None:
            extent = min(extent, old)
        narrowed.append((root_dim, extent, size))
    shape = ir.MemRefType(op.results[0].type).shape
    kept, j = [], 0
    for root_dim, extent, size in narrowed:
        if j < len(shape) and size == shape[j]:  # a dynamic size stays dynamic
            kept.append((root_dim, extent))
            j += 1
        elif size != 1:
            return _View(source.root, None)
    return _View(source.root, kept if j == len(shape) else None)


def _view(value: ir.Value, depth: int = 0) -> _View:
    """What buffer ``value`` views, followed through subviews, casts, loop-carried
    buffers and both branches of an ``scf.if`` (which must agree)."""
    if depth > 1000:
        return _UNKNOWN
    if isinstance(value, ir.BlockArgument):
        owner = _operation(value.owner.owner)
        if owner.name == "func.func":
            shape = ir.MemRefType(value.type).shape
            dims = [
                (d, None if size == _DYNAMIC else size) for d, size in enumerate(shape)
            ]
            return _View(value, dims)
        if owner.name == "scf.for" and value.arg_number > 0:
            return _view(owner.operands[3 + value.arg_number - 1], depth + 1)
        return _UNKNOWN
    result = ir.OpResult(value)
    op = _operation(result.owner)
    if op.name == "memref.subview":
        return _subview(op, _view(op.operands[0], depth + 1))
    if op.name == "memref.cast":
        return _view(op.operands[0], depth + 1)
    if op.name in _RESHAPES:
        inner = _view(op.operands[0], depth + 1)
        return _View(inner.root, None)
    if op.name in ("memref.alloc", "memref.alloca"):
        return _View(op, None)
    if op.name == "scf.for":
        return _view(op.operands[3 + result.result_number], depth + 1)
    if op.name == "scf.if":
        views = []
        for region in op.regions:
            block = region.blocks[0]
            yielded = block.operations[len(block.operations) - 1].operands
            views.append(_view(yielded[result.result_number], depth + 1))
        first, second = views
        if first.root is None or second.root is None or first.root != second.root:
            return _UNKNOWN
        return first if first.dims == second.dims else _View(first.root, None)
    return _UNKNOWN


def _marked_dims(root: object) -> list[int] | None:
    """The tensor-position dims of a marked entry argument, else ``None``."""
    if not isinstance(root, ir.BlockArgument):
        return None
    owner = _operation(root.owner.owner)
    if owner.name != "func.func" or "arg_attrs" not in owner.attributes:
        return None
    attrs = ir.ArrayAttr(owner.attributes["arg_attrs"])
    if root.arg_number >= len(attrs):
        return None
    attr = ir.DictAttr(attrs[root.arg_number])
    if MARK not in attr:
        return None
    return [ir.IntegerAttr(dim).value for dim in ir.ArrayAttr(attr[MARK])]


def _covers_others(view: _View, dims: list[int]) -> bool:
    """Whether ``view`` of a marked argument may span more along one of its
    tensor-position ``dims`` than an iteration stores there (its whole extent, or
    an extent not known)."""
    if view.dims is None:
        return True
    shape = ir.MemRefType(view.root.type).shape
    spanned = dict(view.dims)
    for dim in dims:
        if dim not in spanned:
            continue  # a unit dim dropped from the view: one position
        extent = spanned[dim]
        if extent is None or (shape[dim] != _DYNAMIC and extent >= shape[dim] > 1):
            return True
    return False


def _walk(op: ir.Operation, name: str) -> list[ir.Operation]:
    found: list[ir.Operation] = []

    def visit(visited: ir.Operation) -> ir.WalkResult:
        if visited.name == name:
            found.append(visited)
        return ir.WalkResult.ADVANCE

    op.walk(visit)
    return found


def check_function(function: ir.Operation) -> None:
    """Raise ``ProgramsCopyError`` if a forall of bufferized ``function`` may copy a
    region of a marked argument back (see the module docstring)."""
    name = ir.StringAttr(function.attributes["sym_name"]).value
    if not any(_marked_dims(arg) is not None for arg in _arguments(function)):
        return
    for forall in _walk(function, "scf.forall"):
        for copy in _walk(forall, "memref.copy"):
            source, target = _view(copy.operands[0]), _view(copy.operands[1])
            if target.root is None:
                raise ProgramsCopyError(
                    f"{name}: a copy in a parallel grid writes into a buffer the check "
                    "can't trace: it may be a tensor the iterations share"
                )
            dims = _marked_dims(target.root)
            if dims is None:
                continue
            if _marked_dims(source.root) is not None:
                raise ProgramsCopyError(
                    f"{name}: an iteration of a parallel grid copies a region of a "
                    "tensor the iterations share onto it, rewriting the others' "
                    "elements"
                )
            if _covers_others(target, dims):
                raise ProgramsCopyError(
                    f"{name}: an iteration of a parallel grid writes a copy back over "
                    "more of a tensor the iterations share than it stores (the "
                    "whole extent of a dim it stores at positions read from a "
                    "tensor), which would lose the others' stores"
                )


def _arguments(function: ir.Operation) -> list[ir.Value]:
    blocks = function.regions[0].blocks
    return list(blocks[0].arguments) if len(blocks) else []


@transform_op(modifies_payload=True)
class CheckProgramsInPlaceOp(
    HelionTransformDialect.Operation, name="check_programs_in_place"
):
    """Record a refusal on the module if a parallel grid's shared tensor was copied
    (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "CheckProgramsInPlaceOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for function in payload_ops(state, op.target, func.FuncOp):
            try:
                check_function(function.operation)
            except ProgramsCopyError as error:
                _refuse(function.operation, str(error))
            except Exception as error:
                _refuse(
                    function.operation,
                    f"the in-place check of a parallel grid failed: {error!r}",
                )
        return DiagnosedSilenceableFailure.Success


def _module_of(op: ir.Operation) -> ir.Operation:
    op = _operation(op)
    while op.name != "builtin.module":
        op = _operation(op.parent)
    return op


def _refuse(function: ir.Operation, message: str) -> None:
    _module_of(function).attributes[REFUSAL] = ir.StringAttr.get(message)


def raise_refusal(module: ir.Module) -> None:
    """Raise the refusal the check recorded on lowered ``module``, if any."""
    attributes = module.operation.attributes
    if REFUSAL in attributes:
        raise ProgramsCopyError(ir.StringAttr(attributes[REFUSAL]).value)


def check_programs_in_place(target: ir.Value) -> None:
    """snake_case wrapper to create a CheckProgramsInPlaceOp."""
    CheckProgramsInPlaceOp(target=target)
