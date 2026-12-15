"""``skip_padding_contractions`` and ``split_padded_contractions``: the partial tile
of a size that is not a multiple of the tile computed per AMX block of its padded
rows, not per register tile.

A tile that its loop's size ends inside (e.g. the last row tile of a GEMM over a
token count, or of 100 rows in tiles of 64) reads its operand through a
``tensor.pad`` of a dynamic amount. Register tiling cuts the pad with the
contraction: ``version_padded_operands`` then reads the register tiles that pad
nothing in place, the edge tile copies its rows into a zero-padded buffer, and a tile
past the end multiplies a ``tensor.generate`` of zeros (tiling's guard of an empty
slice). With lighthouse's register tiles of two AMX
blocks of rows, the edge tile copied and multiplied a whole register tile of rows over
all of K even when one row is in it, and the tiles past the end multiplied zeros.

- ``skip_padding_contractions`` (after ``version_padded_operands``): contractions
  multiplying such a guard's zeros yield their initial value. The products they skip
  are of padded elements: zero times the other operand, so the results differ only
  where that operand holds an infinity or NaN (whose product with zero is NaN). Those
  elements are padding; a consumer that reduces over the padded dim (e.g. a column sum
  of the accumulator) no longer sees that NaN.
- ``split_padded_contractions`` (after it): in the partial version of a grid tile
  versioned full/partial, the edge tile's contraction, the one reading a pad of rows,
  is split into AMX blocks (16) along the padded loop: a block past the pad's source
  yields its initial value, the others read their whole rows in place or pad their
  own rows. The register tiles that pad nothing keep their size.

Matched: ``skip_padding_contractions``: linalg contractions with one result whose
input is a ``tensor.generate`` yielding a constant zero, in the then-block of an
``scf.if`` whose else-block holds a ``tensor.pad`` of dynamic amounts at the high end
(tiling's guard of a pad's empty slices), the padded dims mapping to parallel loops of
the result. ``split_padded_contractions``: ``linalg.contract`` ops with one result,
on AMX (``is_amx_bf16_contraction``, not ``AMX_OFF_ATTR_NAME``), of static operand
shapes, inside the else-region of an ``scf.if`` versioning a grid tile on being full
(a chain of them in an ``scf.forall``), with an input defined by a ``tensor.pad`` of
a constant zero padding one dim at the high end by a dynamic amount, of a source
static in its other dims, the dim mapping to a parallel loop of the result longer than
one AMX block and a multiple of it. Other ops are left alone."""

from collections.abc import Iterator

from lighthouse.dialects.transform.transform_ext.utils.tiling.target_caps import (
    is_amx_bf16_contraction,
)
from lighthouse.execution.target import TargetInfo
from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import scf
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .pin_amx_off_tile_sizes import AMX_OFF_ATTR_NAME
from .utils import is_linalg
from .utils import payload_ops

# Rows (and f32 columns) of one AMX tile register: the smallest block the AMX rewrite takes.
AMX_BLOCK = 16


def _contractions(state: transform.TransformState, target: ir.Value) -> list[ir.OpView]:
    return [
        found
        for found in payload_ops(state, target, ir.OpView)
        if is_linalg(found)
        and linalg.isa_contraction_op(found)
        and len(found.results) == 1
    ]


def _result_parallel_loops(
    op: ir.OpView, index: int, dims: list[int]
) -> list[int] | None:
    """The loops of input ``index``'s ``dims``, if each is a parallel loop that the
    result is indexed by, else ``None``."""
    maps = [ir.AffineMapAttr(m).value for m in linalg.get_indexing_maps(op)]
    out_loops = {
        e.position for e in maps[-1].results if isinstance(e, ir.AffineDimExpr)
    }
    loops = []
    for dim in dims:
        expr = maps[index].results[dim]
        if not isinstance(expr, ir.AffineDimExpr):
            return None
        loop = expr.position
        # A contraction's loops that index its result are its parallel ones.
        if loop not in out_loops:
            return None
        loops.append(loop)
    return loops


def _dynamic_high_padded_dims(pad: tensor.PadOp) -> list[int] | None:
    """The dims ``pad`` pads at the high end by a dynamic amount, if it pads by
    nothing else and has a static result shape, else ``None``."""
    dynamic = ir.ShapedType.get_dynamic_size()
    if not ir.RankedTensorType(pad.result.type).has_static_shape:
        return None
    if any(amount != 0 for amount in pad.static_low):
        return None
    if any(amount not in (0, dynamic) for amount in pad.static_high):
        return None
    dims = [d for d, amount in enumerate(pad.static_high) if amount == dynamic]
    return dims or None


def _is_zero(value: ir.Value) -> bool:
    """Whether ``value`` is an ``arith.constant`` zero (float or integer)."""
    if not isinstance(value, ir.OpResult):
        return False
    const = value.owner.opview
    if not isinstance(const, arith.ConstantOp):
        return False
    attr = const.value
    if isinstance(attr, ir.FloatAttr):
        return attr.value == 0.0
    if isinstance(attr, ir.IntegerAttr):
        return attr.value == 0
    return False


def _pads_in(block: ir.Block) -> Iterator[tensor.PadOp]:
    """The ``tensor.pad`` ops in ``block`` and the regions of its ops."""
    for inner in block.operations:
        if isinstance(inner.opview, tensor.PadOp):
            yield inner.opview
        for region in inner.regions:
            for nested in region.blocks:
                yield from _pads_in(nested)


def _guard_pad(value: ir.Value) -> tensor.PadOp | None:
    """The pad of the guard whose zeros ``value`` is: ``value`` a
    ``tensor.generate`` of a constant zero in the then-block of an ``scf.if``
    whose else-block pads the same shape by dynamic amounts at the high end."""
    if not isinstance(value, ir.OpResult):
        return None
    generate = value.owner.opview
    if not isinstance(generate, tensor.GenerateOp):
        return None
    body = list(generate.body.blocks[0].operations)
    if len(body) != 1 or not _is_zero(body[0].operands[0]):
        return None
    parent = generate.operation.parent.opview
    if not isinstance(parent, scf.IfOp) or len(parent.regions[1].blocks) != 1:
        return None
    if generate.operation.block != parent.then_block:
        return None
    for pad in _pads_in(parent.regions[1].blocks[0]):
        if pad.result.type == value.type and _dynamic_high_padded_dims(pad):
            return pad
    return None


def _operation(op: ir.Operation | ir.OpView | None) -> ir.Operation | None:
    return None if op is None else op.operation


def _is_versioning_if(op: ir.Operation) -> bool:
    """Whether ``op`` is an ``scf.if`` versioning a grid tile on being full
    (``_lower_tile``): its condition ``arith.cmpi eq`` of an ``affine.min`` computed
    from an induction variable of the enclosing ``scf.forall`` and a constant, placed
    in that ``scf.forall`` or in a region of such an ``scf.if``."""
    if op.name != "scf.if":
        return False
    parent = _operation(op.parent)
    while parent is not None and parent.name == "scf.if":
        if not _is_versioning_if(parent):
            return False
        parent = _operation(parent.parent)
    if parent is None or parent.name != "scf.forall":
        return False
    cond = op.operands[0]
    if not isinstance(cond, ir.OpResult):
        return False
    cmp = _operation(cond.owner)
    if cmp.name != "arith.cmpi":
        return False
    if ir.IntegerAttr(cmp.attributes["predicate"]).value != 0:  # eq
        return False
    size, tile = cmp.operands
    if not isinstance(tile, ir.OpResult) or tile.owner.name != "arith.constant":
        return False
    if not isinstance(size, ir.OpResult) or size.owner.name != "affine.min":
        return False
    ivs = list(parent.regions[0].blocks[0].arguments)
    return _depends_on(size, ivs)


def _depends_on(value: ir.Value, roots: list[ir.Value]) -> bool:
    """Whether ``value`` is computed from one of ``roots`` (e.g. a grid index read
    through a table of tile positions)."""
    seen: set[int] = set()
    stack = [value]
    while stack:
        current = stack.pop()
        if current in roots:
            return True
        if not isinstance(current, ir.OpResult):
            continue
        op = _operation(current.owner)
        if id(op) in seen:
            continue
        seen.add(id(op))
        stack.extend(op.operands)
    return False


def _in_partial_grid_tile(op: ir.OpView) -> bool:
    """Whether ``op`` lies in the else-region of an ``scf.if`` versioning a grid
    tile on being full (:func:`_is_versioning_if`): the partial version along some
    grid dim. Loops without that versioning (an inner tile loop over the runtime
    size, a grid whose programs share a region) are left as they are: every one of
    their tiles runs the versioned register tiles, and the split edge's code would
    run in all of them."""
    child = op.operation
    while True:
        parent = _operation(child.parent)
        if parent is None or parent.name in ("builtin.module", "func.func"):
            return False
        if _is_versioning_if(parent):
            else_blocks = list(parent.regions[1].blocks)
            if else_blocks and child.block == else_blocks[0]:
                return True
        child = parent


@transform_op(modifies_payload=True)
class SkipPaddingContractionsOp(
    HelionTransformDialect.Operation, name="skip_padding_contractions"
):
    """Replace contractions of a pad guard's zeros by their initial value (see the
    module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SkipPaddingContractionsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for contraction in _contractions(state, op.target):
            inputs = len(contraction.operands) - len(contraction.results)
            for index in range(inputs):
                pad = _guard_pad(contraction.operands[index])
                if pad is None:
                    continue
                dims = _dynamic_high_padded_dims(pad)
                if _result_parallel_loops(contraction, index, dims) is None:
                    continue
                init = contraction.operands[inputs]
                contraction.results[0].replace_all_uses_with(init)
                contraction.operation.erase()
                break
        return DiagnosedSilenceableFailure.Success


def _split_operand(value: ir.Value, dim: int, offset: int) -> ir.Value:
    """The ``AMX_BLOCK`` elements of static ``value`` from ``offset`` along ``dim``."""
    shape = list(ir.RankedTensorType(value.type).shape)
    rank = len(shape)
    offsets = [0] * rank
    offsets[dim] = offset
    sizes = list(shape)
    sizes[dim] = AMX_BLOCK
    element = ir.RankedTensorType(value.type).element_type
    return tensor.ExtractSliceOp(
        ir.RankedTensorType.get(sizes, element),
        value,
        [],
        [],
        [],
        offsets,
        sizes,
        [1] * rank,
    ).result


def _split_block(
    contraction: ir.OpView,
    index: int,
    pad: tensor.PadOp,
    dim: int,
    loop: int,
    offset: int,
    result: ir.Value,
) -> ir.Value:
    """``result`` with the contraction's block of ``AMX_BLOCK`` rows of its loop
    ``loop`` from ``offset`` inserted: its init where the pad's source ends
    before it, else the contraction of the block, its source rows padded."""
    index_type = ir.IndexType.get()
    maps = [ir.AffineMapAttr(m).value for m in linalg.get_indexing_maps(contraction)]
    inputs = len(contraction.operands) - len(contraction.results)
    init = contraction.operands[inputs]
    out_dim = next(
        i
        for i, e in enumerate(maps[-1].results)
        if isinstance(e, ir.AffineDimExpr) and e.position == loop
    )
    block_init = _split_operand(init, out_dim, offset)
    source = pad.source
    length = tensor.DimOp(source, arith.ConstantOp(index_type, dim).result).result
    rest = arith.SubIOp(length, arith.ConstantOp(index_type, offset).result).result
    zero = arith.ConstantOp(index_type, 0).result
    block = arith.ConstantOp(index_type, AMX_BLOCK).result
    empty = arith.CmpIOp(arith.CmpIPredicate.sle, rest, zero).result
    branch = scf.IfOp(empty, [block_init.type], has_else=True)
    with ir.InsertionPoint(branch.then_block):
        scf.YieldOp([block_init])
    src_type = ir.RankedTensorType(source.type)
    rank = src_type.rank
    dynamic = ir.ShapedType.get_dynamic_size()
    static_offsets = [0] * rank
    static_offsets[dim] = offset
    block_shape = list(src_type.shape)
    block_shape[dim] = AMX_BLOCK
    block_type = ir.RankedTensorType.get(block_shape, src_type.element_type)

    def contract(lhs: ir.Value) -> None:
        operands = []
        for i in range(inputs):
            if i == index:
                operands.append(lhs)
                continue
            value = contraction.operands[i]
            dims = [
                d
                for d, e in enumerate(maps[i].results)
                if isinstance(e, ir.AffineDimExpr) and e.position == loop
            ]
            operands.append(_split_operand(value, dims[0], offset) if dims else value)
        scf.YieldOp([linalg.contract(*operands, outs=[block_init], indexing_maps=maps)])

    with ir.InsertionPoint(branch.else_block):
        # A block of whole source rows reads them in place; the edge block
        # pads its rows.
        whole = arith.CmpIOp(arith.CmpIPredicate.sge, rest, block).result
        inner = scf.IfOp(whole, [block_init.type], has_else=True)
        with ir.InsertionPoint(inner.then_block):
            contract(
                tensor.ExtractSliceOp(
                    block_type,
                    source,
                    [],
                    [],
                    [],
                    static_offsets,
                    block_shape,
                    [1] * rank,
                ).result
            )
        with ir.InsertionPoint(inner.else_block):
            # The guards make 0 < rest < AMX_BLOCK here. Clamped all the same:
            # loop-invariant code motion may hoist the slice and the pad out of
            # the guards, and then they must still be valid (read nothing).
            edge = arith.MinSIOp(arith.MaxSIOp(rest, zero).result, block).result
            static_sizes = list(src_type.shape)
            static_sizes[dim] = dynamic
            rows = tensor.ExtractSliceOp(
                ir.RankedTensorType.get(static_sizes, src_type.element_type),
                source,
                [],
                [edge],
                [],
                static_offsets,
                static_sizes,
                [1] * rank,
            ).result
            static_high = [0] * rank
            static_high[dim] = dynamic
            padded = tensor.PadOp(
                block_type,
                rows,
                [],
                [arith.SubIOp(block, edge).result],
                [0] * rank,
                static_high,
            )
            body = padded.regions[0].blocks.append(*([index_type] * rank))
            with ir.InsertionPoint(body):
                # A zero of its own: the original pad's value may be defined
                # inside that pad's body.
                tensor.YieldOp(_zero(src_type.element_type))
            contract(padded.result)
        scf.YieldOp([inner.results[0]])
    shape = list(ir.RankedTensorType(result.type).shape)
    offsets = [0] * len(shape)
    offsets[out_dim] = offset
    sizes = list(shape)
    sizes[out_dim] = AMX_BLOCK
    return tensor.InsertSliceOp(
        branch.results[0],
        result,
        [],
        [],
        [],
        offsets,
        sizes,
        [1] * len(shape),
    ).result


def _pad_value(pad: tensor.PadOp) -> ir.Value:
    """The value ``pad``'s body yields (its padding value)."""
    ops = list(pad.regions[0].blocks[0].operations)
    return ops[-1].operands[0]


def _zero(element: ir.Type) -> ir.Value:
    """An ``arith.constant`` zero of float or integer type ``element``."""
    if isinstance(element, ir.IntegerType):
        return arith.ConstantOp(element, 0).result
    return arith.ConstantOp(element, 0.0).result


@transform_op(modifies_payload=True)
class SplitPaddedContractionsOp(
    HelionTransformDialect.Operation, name="split_padded_contractions"
):
    """Split contractions reading a pad of rows into AMX blocks along
    the padded loop (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "SplitPaddedContractionsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        host = TargetInfo.host()
        for contraction in _contractions(state, op.target):
            # Rebuilt as linalg.contract: other ops would lose their attributes.
            if not isinstance(contraction, linalg.ContractOp):
                continue
            if AMX_OFF_ATTR_NAME in contraction.operation.attributes:
                continue
            if not is_amx_bf16_contraction(contraction, host):
                continue
            if not _in_partial_grid_tile(contraction):
                continue
            split = _split_site(contraction)
            if split is None:
                continue
            index, pad, dim, loop, size = split
            with ir.InsertionPoint(contraction), contraction.location:
                inputs = len(contraction.operands) - len(contraction.results)
                result = contraction.operands[inputs]
                for offset in range(0, size, AMX_BLOCK):
                    result = _split_block(
                        contraction, index, pad, dim, loop, offset, result
                    )
            contraction.results[0].replace_all_uses_with(result)
            contraction.operation.erase()
        return DiagnosedSilenceableFailure.Success


def _split_site(
    contraction: ir.OpView,
) -> tuple[int, tensor.PadOp, int, int, int] | None:
    """``(input index, pad, padded dim, its loop, its size)`` of a contraction
    whose input is a pad of rows at the high end along one dim, a
    result-parallel loop of static length longer than one AMX block and a
    multiple of it, the pad's source static in its other dims and every other
    operand static; else ``None``."""
    inputs = len(contraction.operands) - len(contraction.results)
    if not all(
        ir.RankedTensorType(v.type).has_static_shape for v in contraction.operands
    ):
        return None
    for index in range(inputs):
        value = contraction.operands[index]
        if not isinstance(value, ir.OpResult):
            continue
        pad = value.owner.opview
        if not isinstance(pad, tensor.PadOp):
            continue
        dims = _dynamic_high_padded_dims(pad)
        if not dims or len(dims) != 1:
            continue
        loops = _result_parallel_loops(contraction, index, dims)
        if not loops:
            continue
        size = ir.RankedTensorType(pad.result.type).shape[dims[0]]
        src = list(ir.RankedTensorType(pad.source.type).shape)
        if size <= AMX_BLOCK or size % AMX_BLOCK:
            continue
        if any(n < 0 for i, n in enumerate(src) if i != dims[0]):
            continue
        if not _is_zero(_pad_value(pad)):
            continue
        return index, pad, dims[0], loops[0], size
    return None


def split_padded_contractions(target: ir.Value) -> SplitPaddedContractionsOp:
    """snake_case wrapper to create a SplitPaddedContractionsOp."""
    return SplitPaddedContractionsOp(target=target)


def skip_padding_contractions(target: ir.Value) -> SkipPaddingContractionsOp:
    """snake_case wrapper to create a SkipPaddingContractionsOp."""
    return SkipPaddingContractionsOp(target=target)
