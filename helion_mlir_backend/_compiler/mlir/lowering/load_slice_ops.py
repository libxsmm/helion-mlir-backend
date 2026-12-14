"""Helion tile loads: an extract slice of the tensor's current value."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import helion.language.memory_ops as memory_ops
from mlir.dialects import arith as arith_d
from mlir.dialects import linalg as linalg_d
from mlir.dialects import tensor as tensor_d
import mlir.ir as ir
import torch

from ..analysis.tensor_effects import host_tensor_name
from ..aten_bridge import call_helper
from ..support import UnsupportedOperationError
from ..support import ValueNotFoundError
from . import emit
from . import indexed_access
from . import tensor_positions
from .host_tensor_ops import current_view
from .padding import tile_bounds
from .registry import lowers
from .view_ops import reshape

if TYPE_CHECKING:
    from ..build_context import BuildContext
    from .slice_plan import SlicePlan


@lowers(memory_ops.load)
def lower_load(ctx: BuildContext, node: torch.fx.Node) -> ir.Value:
    """``hl.load(tensor, index, extra_mask)``: a tile of the tensor's current value.

    Elements outside the loop or the tensor, or where ``extra_mask`` is false, are 0.
    """
    from .slice_plan import plan_slice

    tensor_node, index_nodes = node.args[:2]
    extra_mask = _arg(node, 2, "extra_mask")
    name = host_tensor_name(tensor_node)
    if name is not None and name in ctx.tensors:
        tensor_value = ctx.tensors.value(name)
        owned = ctx.tensors.owned(name)
    elif node in ctx.view_reads:
        tensor_value, owned = current_view(ctx, node)
    else:
        tensor_value = ctx.get_value(tensor_node)
        owned = {}
    if tensor_value is None:
        raise ValueNotFoundError(tensor_node, context="loaded tensor")

    plan = plan_slice(
        ctx,
        [item for item in index_nodes if item is not None],
        tensor_value,
        owned,
        name,
        masked=extra_mask is not None,
        load=True,
    )
    mask = None
    if extra_mask is not None:
        mask = _only_inside(ctx, node, plan, extra_mask)
    loaded = _load_planned(ctx, node, tensor_value, plan, mask)
    if name is not None and name in ctx.programs_shared:
        loaded = _own_value(loaded)
    if None in index_nodes:
        loaded = reshape(loaded, _with_new_axes(loaded, index_nodes, plan))
    if mask is None:
        return loaded
    return call_helper(
        ctx, node, torch.ops.aten.where.ScalarOther, (mask, loaded, 0), {}
    )


def _own_value(loaded: ir.Value) -> ir.Value:
    """A load from a tensor the grid's iterations share, as a value of its own (a
    load reads values, as Triton's does): a view of the shared region kept across a
    store into it would make bufferization copy the whole region."""
    if not isinstance(loaded.type, ir.RankedTensorType):
        return loaded
    loaded_type = ir.RankedTensorType(loaded.type)
    init = emit.empty(emit.sizes(loaded), loaded_type.element_type)
    return linalg_d.copy(loaded, outs=[init])


def _load_planned(
    ctx: BuildContext,
    node: torch.fx.Node,
    tensor: ir.Value,
    plan: SlicePlan,
    mask: object,
) -> ir.Value:
    """The tile ``plan`` selects, indexed by its index tensor, if any. Whatever a lane
    holds that isn't real or that the mask turns off, it reads inside of ``tensor``;
    ``mask`` only saves loads."""
    dimension = _lanes_dim(plan)
    if any(dim.extent == 0 for dim in plan.dims):
        return _nothing_to_read(tensor, plan)
    if dimension is None:
        return load_tile(tensor, plan)
    index = plan.dims[dimension].index
    index_node = [item for item in node.args[1] if item is not None][dimension]
    position = dimension - sum(1 for dim in plan.reduced_dims() if dim < dimension)
    bounds = _real_bounds(ctx, index_node)
    if ctx.loops_over_lanes and position < len(plan.value_shape()) - 1:
        rows = _mask_of_lanes(mask, index, _dims_behind(node, plan, dimension))
        return indexed_access.gather_rows(
            ctx, tensor, plan, dimension, position, bounds.get(0), rows
        )
    extent = plan.dims[dimension].extent
    loaded = _gather(ctx, node, load_tile(tensor, plan), position, index, extent)
    if not bounds:
        return loaded
    # The index's padding is a position too: 0 there, as in other loads.
    return emit.mask(loaded, {position + dim: at for dim, at in bounds.items()}, 0)


def _lanes_dim(plan: SlicePlan) -> int | None:
    """The tensor's dim with an index tensor, if any. Helion and torch agree on the
    result shape for one that is 1-D or indexes a 1-D tensor; they differ beyond that."""
    lanes = plan.lanes()
    if not lanes:
        return None
    rank = ir.RankedTensorType(plan.dims[lanes[0]].index.type).rank
    if len(lanes) > 1 or (len(plan.dims) > 1 and rank != 1):
        raise UnsupportedOperationError(
            "load", reason="only one 1-D index tensor per load is supported"
        )
    return lanes[0]


def _only_inside(
    ctx: BuildContext, node: torch.fx.Node, plan: SlicePlan, extra_mask: object
) -> object:
    """``extra_mask``, false where a position read from a tensor is outside."""
    inside, dimension = plan.insides(), _lanes_dim(plan)
    if not inside and dimension is None:
        return extra_mask
    i1 = ir.IntegerType.get_signless(1)
    mask = (
        ctx.get_value(extra_mask)
        if isinstance(extra_mask, torch.fx.Node)
        else emit.constant(i1, bool(extra_mask))
    )
    tiles = []
    if isinstance(mask.type, ir.RankedTensorType):
        tiles.append(mask)
    else:
        inside.append(mask)
    if dimension is not None:
        index = plan.dims[dimension].index
        shape = list(ir.RankedTensorType(index.type).shape)
        behind = _dims_behind(node, plan, dimension)
        positions = reshape(index, shape + [1] * behind)
        limit = ctx.as_index(plan.dims[dimension].extent)

        def is_inside(values: list[ir.Value]) -> ir.Value:
            position = emit.cast_scalar(values[0], ir.IndexType.get())
            return tensor_positions.is_inside(position, limit)

        tiles.append(emit.elementwise([positions], i1, is_inside))

    def every(values: list[ir.Value]) -> ir.Value:
        return functools.reduce(arith_d.andi, [*values, *inside])

    return emit.elementwise(tiles, i1, every) if tiles else every([])


def _dims_behind(node: torch.fx.Node, plan: SlicePlan, dimension: int) -> int:
    """How many dims of the loaded value are behind those of tensor dim ``dimension``,
    with the index's None axes."""
    items = node.args[1]
    at = [i for i, item in enumerate(items) if item is not None][dimension]
    kept = sum(not dim.reduces for dim in plan.dims[dimension + 1 :])
    return kept + sum(item is None for item in items[at + 1 :])


def _mask_of_lanes(mask: object, index: ir.Value, behind: int) -> ir.Value | None:
    """``mask`` as one value per element of ``index``, if it's that: the same for the
    ``behind`` other dims of the loaded value."""
    (lanes,) = ir.RankedTensorType(index.type).shape
    if not isinstance(mask, ir.Value) or not isinstance(mask.type, ir.RankedTensorType):
        return None
    shape = list(ir.RankedTensorType(mask.type).shape)
    return reshape(mask, [lanes]) if shape == [lanes] + [1] * behind else None


def _nothing_to_read(tensor: ir.Value, plan: SlicePlan) -> ir.Value:
    """What a position read from a tensor loads along a dim of size 0: there is none
    inside, so no loop reaches this."""
    sizes = []
    for dim in plan.dims:
        if dim.kind == "lanes":
            sizes += emit.sizes(dim.index)
        elif not dim.reduces:
            sizes.append(
                dim.size if ir.ShapedType.is_dynamic_size(dim.tile) else dim.tile
            )
    return emit.filled(sizes, ir.RankedTensorType(tensor.type).element_type, 0)


def _gather(
    ctx: BuildContext,
    node: torch.fx.Node,
    loaded: ir.Value,
    dim: int,
    index: ir.Value,
    extent: emit.Size,
) -> ir.Value:
    """``loaded``, whose ``dim`` has ``extent`` elements, indexed along it by the
    ``index`` tensor, via ``aten.index.Tensor``."""
    i64 = ir.IntegerType.get_signless(64)  # torch-mlir fails on narrower ones.
    size = emit.cast_scalar(ctx.as_index(extent), i64)
    inside = emit.elementwise(
        [index],
        i64,
        lambda at: tensor_positions.nearest_inside(emit.cast_scalar(at[0], i64), size),
    )
    indices = [None] * dim + [inside]
    return call_helper(ctx, node, torch.ops.aten.index.Tensor, (loaded, indices), {})


def _real_bounds(ctx: BuildContext, index_node: torch.fx.Node) -> dict[int, ir.Value]:
    """The real sizes of the partial tiles that ``index_node`` is over, by its dims."""
    return tile_bounds(ctx, index_node, ctx.block_id_to_valid)


def _with_new_axes(
    loaded: ir.Value, index_nodes: list[object], plan: SlicePlan
) -> list[int]:
    """The shape of ``loaded`` with a unit dim at each ``None`` of the index."""
    sizes = iter(ir.RankedTensorType(loaded.type).shape)
    dims = iter(plan.dims)
    shape = []
    for item in index_nodes:
        if item is None:
            shape.append(1)
        elif not next(dims).reduces:
            shape.append(next(sizes))
    return shape + list(sizes)


def load_tile(tensor: ir.Value, plan: SlicePlan) -> ir.Value:
    """The tile ``plan`` selects, zero-padded past the real part, reduced dims dropped.

    The extract keeps every dim; only the scalar-indexed ones are collapsed, by
    position, since letting MLIR infer dropped unit dims is ambiguous when a
    kept tile dim also has extent 1.
    """
    loaded = emit.extract_slice(tensor, plan.offsets(), plan.sizes())
    if plan.is_partial():
        loaded = emit.pad_high(loaded, plan.sizes(), plan.tile_shape())
    reduced_dims = set(plan.reduced_dims())
    if not reduced_dims:
        return loaded
    element_type = ir.RankedTensorType(tensor.type).element_type
    result_type = ir.RankedTensorType.get(plan.value_shape(), element_type)
    rank = len(plan.dims)
    reassociation = emit.reassociation(rank, reduced_dims)
    return tensor_d.CollapseShapeOp(result_type, loaded, reassociation).result


def _arg(node: torch.fx.Node, position: int, name: str) -> object:
    if len(node.args) > position:
        return node.args[position]
    return node.kwargs.get(name)
