"""Authoritative per-dimension slice plan from Helion index metadata.

Instead of re-deriving geometry from sizes/extents or heuristics, a SlicePlan
captures what each index position actually means (block id, scalar, full slice)
and gives one canonical (offsets, sizes) pair for tensor extract/insert
operations. A tile has a static extent (see ``BlockGeometry.tile_extent``), or
the runtime extent of a full slice of a runtime-sized dim; at the end of its
loop or tensor only its first ``size`` elements are real (loads zero-pad the
rest, stores drop it).
"""

from __future__ import annotations

from dataclasses import dataclass
from dataclasses import replace
from typing import TYPE_CHECKING
from typing import Literal

from mlir.dialects import arith as arith_d
from mlir.dialects import tensor as tensor_d
import mlir.ir as ir
import torch

from . import emit

if TYPE_CHECKING:
    from ..build_context import BuildContext
    from .tensor_state import OwnedDim


@dataclass(frozen=True)
class DimSlice:
    """Descriptor of a single source/destination dimension slice."""

    kind: Literal["scalar", "tile", "full", "lanes"]
    offset: ir.Value
    size: emit.Size
    """Elements taken from the tensor; fewer than ``tile`` at a boundary."""
    tile: int
    """Extent of this dimension in the loaded or stored tile; the dynamic size
    sentinel when it is the tensor's runtime extent (then ``size`` is all of it)."""
    block_id: int | None = None
    reduces: bool = False
    index: ir.Value | None = None
    """For ``lanes``, the index tensor. A load picks from the slice, which spans the
    whole dimension. A stored value has ``tile`` lanes, the first ``size`` of them real,
    and each lane has its own offset."""
    extent: emit.Size | None = None
    """The dimension's, for a position or ``lanes`` read from a tensor."""
    inside: ir.Value | None = None
    """For a store or a masked load at a position read from a tensor: whether it's in
    the dimension."""


@dataclass(frozen=True)
class SlicePlan:
    """Complete descriptor of a load/store operation's index→dimension mapping."""

    dims: list[DimSlice]

    def offsets(self) -> list:
        """Dynamic offset values for extract/insert_slice, one per base-tensor dimension."""
        return [dim.offset for dim in self.dims]

    def sizes(self) -> list[emit.Size]:
        """Slice sizes for extract/insert_slice, one per base-tensor dimension."""
        return [dim.size for dim in self.dims]

    def tile_shape(self) -> list[int]:
        """Shape of the tile at full rank (``?`` for a runtime extent)."""
        return [dim.tile for dim in self.dims]

    def value_shape(self) -> list[int]:
        """Shape of the loaded/stored value tile (reduced dims omitted)."""
        return [dim.tile for dim in self.dims if not dim.reduces]

    def value_sizes(self) -> list[emit.Size]:
        """Real part of the value tile (reduced dims omitted)."""
        return [dim.size for dim in self.dims if not dim.reduces]

    def value_tile_sizes(self) -> list[emit.Size]:
        """The value tile's dims: static extents, or the runtime size of a dynamic one."""
        return [
            dim.size if ir.ShapedType.is_dynamic_size(dim.tile) else dim.tile
            for dim in self.dims
            if not dim.reduces
        ]

    def is_partial(self) -> bool:
        """Whether the tile may extend past its loop or tensor."""
        return any(
            not ir.ShapedType.is_dynamic_size(dim.tile)
            and (isinstance(dim.size, ir.Value) or dim.size != dim.tile)
            for dim in self.dims
        )

    def reduced_dims(self) -> list[int]:
        """Dimension indices that are scalar-indexed and dropped from the result."""
        return [i for i, dim in enumerate(self.dims) if dim.reduces]

    def lanes(self) -> list[int]:
        """The dimensions indexed by an index tensor."""
        return [i for i, dim in enumerate(self.dims) if dim.kind == "lanes"]

    def insides(self) -> list[ir.Value]:
        """Whether the positions read from a tensor are in their dimensions."""
        return [dim.inside for dim in self.dims if dim.inside is not None]


def plan_slice(
    ctx: BuildContext,
    index_nodes: list | tuple,
    base: ir.Value,
    owned: dict[int, OwnedDim] | None = None,
    name: str | None = None,
    *,
    masked: bool = False,
    load: bool = False,
) -> SlicePlan:
    """Build a SlicePlan from authoritative index metadata.

    Every index position d maps to base tensor dimension d. For each index:
    - Full slice (None) → full: offset 0, size = base extent.
    - Scalar index (grid/tile.begin) → scalar: block_id from symbol, size 1, reduces.
    - Tile index (block_id) → tile: block_id from symbol, tile-extent wide.
    - Literal int → scalar constant offset, size 1, reduces.
    - Scalar computed at run time (``n - 1``) → scalar at that offset, reduces.
    - Position read from a tensor, i.e. an index tensor without dims → scalar.
    - Index tensor → lanes, one position each.

    What a position read from a tensor does outside of the dimension
    (:mod:`.tensor_positions`) is the same for both, and for a position of a loop whose
    range comes from a tensor: a ``load`` takes the nearest one inside, or gives 0 if it's
    ``masked``, and a store is skipped.

    ``owned`` marks dims where ``base`` is only the current iteration's region
    of a larger tensor (see ``tensor_state``); those are indexed from its origin.
    ``name`` is the host tensor ``base`` holds, for its runtime extents.
    ``masked``: the access has an ``extra_mask`` (Helion's zero-padding idiom
    ``hl.load(x, [t.index - 1], extra_mask=t.index >= 1)``), so its indices
    may be negative where the mask is false.

    Raises NodeLoweringError if a tile index cannot be resolved to a block id.
    """
    from ..analysis.signature import runtime_index_expr
    from ..analysis.tensor_positions import position_blocks
    from ..support.errors import NodeLoweringError
    from ..support.errors import UnsupportedOperationError
    from ..support.index_meta import resolve_index_descriptor
    from ..support.index_meta import specialized_blocks
    from . import tensor_positions

    owned = owned or {}
    base_shape = ir.RankedTensorType(base.type).shape
    base_rank = len(base_shape)
    dims: list[DimSlice] = []

    def full(dimension: int, index: slice) -> DimSlice:
        extent = base_shape[dimension]
        if ir.ShapedType.is_dynamic_size(extent):
            return _dynamic_full(
                ctx, index, ctx.sizes.extent(base, dimension, name), extent
            )
        start, stop = _static_slice_bounds(index, extent)
        return DimSlice("full", ctx.index_const(start), stop - start, stop - start)

    if len(index_nodes) > base_rank:
        raise UnsupportedOperationError(
            f"{len(index_nodes)} indices", reason=f"the tensor has {base_rank} dims"
        )
    for dimension, index_node in enumerate(index_nodes):
        extent = base_shape[dimension]

        if isinstance(index_node, slice):
            dims.append(full(dimension, index_node))
            continue

        descriptor = resolve_index_descriptor(ctx, index_node)
        blocks = specialized_blocks(ctx, index_node)
        if descriptor.block_id is None and blocks:
            size = ctx.sizes.extent(base, dimension, name)
            descriptor = replace(
                descriptor, block_id=_block_over(ctx, blocks, size, index_node)
            )
        owner = owned.get(dimension)
        if owner is not None:
            inner = (
                descriptor.block_id is not None
                and descriptor.block_id != owner.block_id
                and not descriptor.is_scalar
                and ctx.geometry.owning_block(descriptor.block_id, {owner.block_id})
                is not None
            )
            if (descriptor.block_id != owner.block_id and not inner) or descriptor.bias:
                raise NodeLoweringError(
                    index_node,
                    reason=(
                        f"dimension {dimension} is owned by block_id "
                        f"{owner.block_id} but indexed by another expression"
                    ),
                )
            zero = ctx.index_const(0)
            if owner.point:
                dims.append(DimSlice("scalar", zero, 1, 1, owner.block_id, True))
                continue
            # The region is the tile's real part; its extent is dynamic when partial.
            size = (
                tensor_d.DimOp(base, ctx.index_const(dimension)).result
                if ir.ShapedType.is_dynamic_size(extent)
                else extent
            )
            if inner:
                dims.append(_inner_tile(ctx, descriptor.block_id, owner.block_id, size))
                continue
            tile = ctx.geometry.tile_extent(owner.block_id)
            dims.append(DimSlice("tile", zero, size, tile, owner.block_id))
            continue

        if isinstance(index_node, int) and not isinstance(index_node, bool):
            dims.append(
                _literal_scalar(
                    ctx, index_node, ctx.sizes.extent(base, dimension, name)
                )
            )
            continue
        on_tensor_bounds = (
            position_blocks(ctx.host_function, index_node) & ctx.tensor_bounds
        )
        if not masked and not ctx.guard_depth:
            _reject_negative(ctx, index_node, dimension, base_shape[dimension])

        if descriptor.is_scalar:
            block_id = descriptor.block_id
            if descriptor.is_offset and block_id in ctx.block_id_to_iv:
                scalar_value = ctx.block_id_to_iv[block_id]
            else:
                scalar_value = ctx.get_value(index_node)
            offset = (
                ctx.cast_to_index(scalar_value)
                if scalar_value is not None
                else ctx.index_const(descriptor.bias)
            )
            if on_tensor_bounds:
                size = ctx.sizes.extent(base, dimension, name)
                dims.append(_read_scalar(ctx, offset, size, load=load, masked=masked))
                continue
            dims.append(DimSlice("scalar", offset, 1, 1, block_id, reduces=True))
            continue

        block_id, bias = descriptor.block_id, descriptor.bias
        shifted = block_id is not None and _may_begin_before(ctx, block_id, bias)
        index = ctx.get_value(index_node) if block_id is None or shifted else None
        if index is not None and isinstance(index.type, ir.RankedTensorType):
            tensor_positions.require_integers(index_node)
            size = ctx.sizes.extent(base, dimension, name)
            if index_node.meta["val"].dim() == 0:
                position = tensor_positions.scalar_of(ctx, index)
                dims.append(_read_scalar(ctx, position, size, load=load, masked=masked))
            elif load:
                dims.append(
                    DimSlice(
                        "lanes",
                        ctx.index_const(0),
                        size,
                        extent,
                        index=index,
                        extent=size,
                    )
                )
            else:
                dims.append(_stored_lanes(ctx, index_node, index, size))
            continue
        if index is not None:
            # A position computed from runtime sizes, e.g. ``n - 1``.
            offset = ctx.cast_to_index(index)
            if on_tensor_bounds:
                size = ctx.sizes.extent(base, dimension, name)
                dims.append(_read_scalar(ctx, offset, size, load=load, masked=masked))
                continue
            if (
                ctx.signature is not None
                and runtime_index_expr(ctx.signature, index_node) is not None
            ):
                extent_value = ctx.as_index(ctx.sizes.extent(base, dimension, name))
                offset = _from_the_end(ctx, offset, extent_value)
            dims.append(DimSlice("scalar", offset, 1, 1, reduces=True))
            continue
        if block_id is None:
            raise NodeLoweringError(
                index_node,
                reason=f"Tile index at dimension {dimension} has no resolvable block id",
                recovery_hint="Ensure all tile indices are in hl.tile() loops with configured block_sizes",
            )
        if block_id not in ctx.geometry.blocks:
            raise NodeLoweringError(
                index_node,
                reason=f"Tile index at dimension {dimension} names unknown block_id {block_id}",
            )
        extent_size = ctx.sizes.extent(base, dimension, name)
        if on_tensor_bounds:
            dims.append(_loop_tile(ctx, block_id, bias, extent_size))
            continue
        offset, size, tile = tile_window(ctx, block_id, bias, extent_size)
        dims.append(DimSlice("tile", offset, size, tile, block_id))

    while len(dims) < base_rank:
        dims.append(full(len(dims), slice(None)))

    return SlicePlan(dims)


def _read_scalar(
    ctx: BuildContext,
    position: ir.Value,
    extent: emit.Size,
    *,
    load: bool,
    masked: bool,
) -> DimSlice:
    """A position read from a tensor, or of a loop whose range comes from one."""
    from . import tensor_positions

    offset = emit.cast_scalar(position, ir.IndexType.get())
    limit = ctx.as_index(extent)
    inside = None
    if masked or not load:
        inside = tensor_positions.is_inside(offset, limit)
    if load:
        offset = tensor_positions.nearest_inside(offset, limit)
    return DimSlice("scalar", offset, 1, 1, reduces=True, extent=extent, inside=inside)


def _may_begin_before(ctx: BuildContext, block_id: int, bias: int) -> bool:
    """Whether ``tile.index + bias`` (``bias < 0``) may begin before the dim:
    its loop's begin isn't a number at least ``-bias``. Such an index is a
    tensor of positions, one per lane, as in the reference mode; the tile's
    window can only be clipped at its end."""
    if bias >= 0 or block_id not in ctx.block_id_to_bounds:
        return False
    begin = ctx.block_id_to_bounds[block_id][0]
    return not (isinstance(begin, int) and begin + bias >= 0)


def _loop_tile(
    ctx: BuildContext, block_id: int, bias: int, extent: emit.Size
) -> DimSlice:
    """The current tile of a loop whose range comes from a tensor, shifted by ``bias``:
    its elements in the dimension, none if it begins before it."""
    from ..support.errors import UnsupportedOperationError
    from . import tensor_positions

    begin = ctx.block_id_to_iv.get(block_id)
    if begin is None:
        raise UnsupportedOperationError(
            "tile index", reason=f"block_id {block_id} is used outside its loop"
        )
    if bias:
        begin = arith_d.addi(begin, ctx.index_const(bias))
    tile = ctx.geometry.tile_extent(block_id)
    count = ctx.as_index(ctx.block_id_to_valid.get(block_id, tile))
    offset, size = tensor_positions.window(begin, count, ctx.as_index(extent), tile)
    return DimSlice("tile", offset, size, tile, block_id)


def _stored_lanes(
    ctx: BuildContext, index_node: torch.fx.Node, index: ir.Value, extent: emit.Size
) -> DimSlice:
    from ..support.errors import UnsupportedOperationError

    if not ctx.loops_over_lanes:
        raise UnsupportedOperationError(
            "store",
            reason="stores indexed by a tensor (scatter) are not supported on this target",
        )
    rank = index_node.meta["val"].dim()
    if rank > 1:
        raise UnsupportedOperationError(
            "a tensor index", reason=f"it has {rank} dims; only 0 or 1 is supported"
        )
    (lanes,) = ir.RankedTensorType(index.type).shape
    real = _real_lanes(ctx, index_node, index)
    return DimSlice(
        "lanes", ctx.index_const(0), real, lanes, index=index, extent=extent
    )


def _real_lanes(
    ctx: BuildContext, index_node: torch.fx.Node, index: ir.Value
) -> emit.Size:
    """The lanes of ``index`` inside their loop: a partial tile's others hold
    padding, or what was computed from it, and must not access anything."""
    from ..support.errors import UnsupportedOperationError
    from .padding import may_be_partial

    block_id = ctx.env.resolve_block_id(index_node.meta["val"].shape[0])
    if block_id is not None and block_id in ctx.block_id_to_valid:
        return ctx.block_id_to_valid[block_id]
    # A dim of a number of lanes has no padding: Helion doesn't combine it with a
    # tile's dim, so a tile reaches it only reduced, with its padding left out.
    if may_be_partial(ctx, index_node.meta["val"].shape[0]):
        raise UnsupportedOperationError(
            "a tensor index reshaped from a partial tile",
            reason="its padding is among the positions, not behind them",
            alternatives=[
                "an index tensor that is one dim's tile",
                "block sizes that divide the sizes they tile, with static_shapes=True",
            ],
        )
    return emit.sizes(index)[0]


def _block_over(
    ctx: BuildContext, blocks: list[int], extent: emit.Size, index_node: torch.fx.Node
) -> int:
    """Which of the active ``blocks`` the tile ``index_node`` of a dim of ``extent``
    belongs to. Loops over the same range from 0 are alike if it has one tile."""
    from ..support.errors import UnsupportedOperationError

    over = [block for block in blocks if ctx.block_id_to_bounds[block] == (0, extent)]
    if len(over) == 1 or (over and extent == 1):
        return over[0]
    raise UnsupportedOperationError(
        "a tile of one element in nested loops",
        reason=(
            f"'{index_node.name}' may be the tile of several loops: "
            "hl.register_block_size gave them the same constant size"
        ),
        alternatives=["hl.tile without a block_size from a dim of size 1"],
    )


def _from_the_end(ctx: BuildContext, offset: ir.Value, extent: ir.Value) -> ir.Value:
    """A runtime position, counted from the end if negative, as a literal one is and
    as torch does. The call refuses one out of bounds (``driver.call_entry``)."""
    negative = arith_d.cmpi(arith_d.CmpIPredicate.slt, offset, ctx.index_const(0))
    return arith_d.select(negative, arith_d.addi(offset, extent), offset)


def _literal_scalar(ctx: BuildContext, index: int, extent: emit.Size) -> DimSlice:
    """A literal integer position; a negative one counts from the end, as in
    Python (``x[-1]`` is the last element)."""
    if isinstance(extent, int) and index >= extent:
        from ..support.errors import UnsupportedOperationError

        raise UnsupportedOperationError(
            "subscript",
            reason=f"index {index} is out of bounds of a dimension of {extent}",
        )
    if index >= 0:
        offset = ctx.index_const(index)
    elif isinstance(extent, int):
        if index < -extent:
            from ..support.errors import UnsupportedOperationError

            raise UnsupportedOperationError(
                "subscript",
                reason=f"index {index} is out of bounds of a dimension of {extent}",
            )
        offset = ctx.index_const(extent + index)
    else:
        offset = arith_d.addi(ctx.as_index(extent), ctx.index_const(index))
    return DimSlice("scalar", offset, 1, 1, None, reduces=True)


def _reject_negative(
    ctx: BuildContext, index_node: object, dimension: int, extent: int
) -> None:
    """Raise if the computed index ``index_node`` of an unconditional, unmasked
    access is negative at its loops' lower bounds (statically:
    ``index_lower_bound``).

    Helion leaves such indices undefined: its codegen may add them to the
    tensor's address unchecked, while torch (and Helion's eager reference
    mode) count them from the end. A shifted window (``x[tile.index - 1]``)
    usually means zero padding, which only a mask or a guard gives
    (``hl.load(..., extra_mask=...)``, an ``if``; those accesses are not
    checked), so the kernel is rejected rather than read before the tensor
    start or wrap silently."""
    from ..support.errors import UnsupportedOperationError
    from ..support.index_meta import index_lower_bound

    bound = index_lower_bound(ctx, index_node)
    if bound is not None and bound < 0:
        size = "?" if ir.ShapedType.is_dynamic_size(extent) else str(extent)
        raise UnsupportedOperationError(
            "subscript",
            reason=(
                f"the index of dimension {dimension} (size {size}) is as low as "
                f"{bound} on the first iteration of its loops, before the "
                "tensor start, and the access is neither masked nor guarded"
            ),
            alternatives=[
                "mask it: hl.load(x, [t.index - 1], extra_mask=t.index >= 1)",
                "guard it with an if",
                "start the loop later (hl.tile(1, n))",
                "pad the tensor on the host",
            ],
        )


def _inner_tile(
    ctx: BuildContext, block_id: int, owner: int, region: emit.Size
) -> DimSlice:
    """``block_id``'s current tile, inside the region of ``owner``'s tile that
    encloses it: offset from the region's origin, real part clamped to the region."""
    tile = ctx.geometry.tile_extent(block_id)
    d0, d1 = ir.AffineDimExpr.get(0), ir.AffineDimExpr.get(1)
    offset = emit.affine_apply(
        d0 - d1, [ctx.block_id_to_iv[block_id], ctx.block_id_to_iv[owner]]
    )
    size = ctx.block_id_to_valid.get(block_id, tile)
    if (
        isinstance(region, int)
        and isinstance(size, int)
        and region % tile == 0
        and size == tile
    ):
        return DimSlice("tile", offset, size, tile, block_id)
    operands = [offset, ctx.as_index(region), ctx.as_index(size)]
    clamped = emit.affine_min([d1 - d0, ir.AffineDimExpr.get(2)], operands)
    return DimSlice("tile", offset, clamped, tile, block_id)


def tile_window(
    ctx: BuildContext, block_id: int, bias: int, extent: emit.Size
) -> tuple[ir.Value, emit.Size, int]:
    """Offset, real size and tile size of ``block_id``'s current tile, shifted by
    ``bias``, in a dimension of ``extent``.

    The real part is what lies inside both the loop and the tensor. The tensor
    bound is only checked when the loop may run past it (e.g. an input smaller
    than the iteration domain, whose excess is then read as zeros); a loop whose
    end is the tensor's extent (the same size value) never does.
    """
    from ..support.errors import UnsupportedOperationError

    tile = ctx.geometry.tile_extent(block_id)
    offset = ctx.block_id_to_iv.get(block_id)
    if offset is None:
        raise UnsupportedOperationError(
            "tile index", reason=f"block_id {block_id} is used outside its loop"
        )
    if bias:
        offset = arith_d.addi(offset, ctx.index_const(bias))
    size = ctx.block_id_to_valid.get(block_id, tile)
    begin, end = ctx.block_id_to_bounds[block_id]
    # A loop over one enclosing tile ends within the enclosing loop.
    outer = block_id
    seen = {block_id}
    while (
        isinstance(end, ir.Value)
        and (outer := ctx.geometry.enclosing_tiles.get(outer)) is not None
        and outer not in seen
        and outer in ctx.block_id_to_bounds
    ):
        seen.add(outer)
        end = ctx.block_id_to_bounds[outer][1]
    low = ctx.index_facts(begin).low
    if low is None or low + bias < 0:
        where = "" if low is None else f" at {low + bias}"
        raise UnsupportedOperationError(
            "tile index",
            reason=f"the loop may start{where}, before the tensor start",
            alternatives=[
                (
                    "a lower bound of tile positions and constants clamped at 0: "
                    "max(tm.begin - 16, 0)"
                ),
                "a runtime bound as hl.constexpr, clamped at 0",
            ],
        )
    if bias < 0 and not (isinstance(begin, int) and begin + bias >= 0):
        raise UnsupportedOperationError(
            "tile index", reason=f"offset {bias} may index before the tensor start"
        )
    if isinstance(end, int) and isinstance(extent, int) and end + bias <= extent:
        return offset, size, tile
    if bias == 0 and isinstance(end, ir.Value) and end == extent:
        return offset, size, tile
    # A loop ending at an enclosing tile's position stays inside that loop's range.
    high = ctx.index_facts(end).high
    if isinstance(extent, int) and high is not None and high + bias <= extent:
        return offset, size, tile
    # A whole tile's version runs only where the tile is inside the tensor, too.
    checks = ctx.whole_tiles.get(block_id)
    if checks is not None:
        checks.append((extent, bias))
        return offset, size, tile
    d0 = ir.AffineDimExpr.get(0)
    if isinstance(extent, int):
        limit, limit_operands = ir.AffineConstantExpr.get(extent), []
    else:
        limit, limit_operands = ir.AffineDimExpr.get(1), [extent]
    offset = emit.affine_min([d0, limit], [offset, *limit_operands])
    remaining = limit - d0
    if isinstance(size, int):
        size = emit.affine_min(
            [ir.AffineConstantExpr.get(size), remaining], [offset, *limit_operands]
        )
    else:
        size = emit.affine_min(
            [remaining, ir.AffineDimExpr.get(1 + len(limit_operands))],
            [offset, *limit_operands, size],
        )
    return offset, size, tile


def _dynamic_full(
    ctx: BuildContext, index: slice, extent: ir.Value, dynamic: int
) -> DimSlice:
    """All of a dimension whose extent is only known at run time."""
    from ..support.errors import UnsupportedOperationError

    if (
        index.step not in (None, 1)
        or index.start not in (None, 0)
        or index.stop is not None
    ):
        raise UnsupportedOperationError(
            "subscript slice",
            reason=f"{index} of a dimension whose size is only known at run time",
        )
    return DimSlice("full", ctx.index_const(0), extent, dynamic)


def _static_slice_bounds(index: slice, extent: int) -> tuple[int, int]:
    """``[start, stop)`` of a unit-step slice with static bounds, Python-style."""
    from ..support.errors import UnsupportedOperationError

    bounds = []
    for value in (index.start, index.stop):
        if isinstance(value, torch.SymInt) and not value.node.expr.free_symbols:
            value = int(value.node.expr)
        bounds.append(value)
    if index.step not in (None, 1) or not all(
        bound is None or isinstance(bound, int) for bound in bounds
    ):
        raise UnsupportedOperationError(
            "subscript slice", reason=f"only static unit-step slices, got {index}"
        )
    start, stop, _ = slice(*bounds).indices(extent)
    return start, max(start, stop)
