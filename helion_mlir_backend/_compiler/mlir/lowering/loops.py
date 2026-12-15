"""Loops: one ``scf.forall`` per root graph over its leading loops whose iterations own
what they store, and an ``scf.for`` for each of the others inside of it; one ``scf.for``
per block id of a nested ``_for_loop``.

Written host tensors are threaded as SSA values (``tensor_state``): a forall
iteration works on its owned region of each written tensor and inserts it back
in the terminator; an ``scf.for`` carries the tensors its body writes.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from helion.language import memory_ops as hl_memory
import helion.language._tracing_ops as tracing_ops
from mlir.dialects import affine as affine_d
from mlir.dialects import arith as arith_d
from mlir.dialects import scf as scf_d
from mlir.dialects import tensor as tensor_d
import mlir.ir as ir
import torch

from ..analysis.disjoint_ranges import split_dim
from ..analysis.geometry import LoopBounds
from ..analysis.geometry import loop_block_ids
from ..analysis.tensor_effects import accessed_tensor
from ..analysis.tensor_effects import is_loop_node
from ..analysis.tensor_effects import subgraph_ids
from ..analysis.tensor_positions import is_tensor_position
from ..analysis.tensor_positions import position_blocks
from ..analysis.tensor_positions import stores_where_tensors_say
from ..aten_bridge import original_args
from ..support import NodeLoweringError
from ..support import UnsupportedOperationError
from . import emit
from .control_flow import carried_positions
from .control_flow import lower_subgraph
from .control_flow import with_carried
from .padding import tile_dims
from .registry import lowers
from .slice_plan import tile_window
from .tensor_positions import require_integers
from .tensor_positions import scalar_of
from .tensor_state import OwnedDim
from .tensor_state import owned_dims
from .tile_index_ops import scalar_tile_value
from helion_mlir_backend.language import _inline_mlir

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..build_context import BuildContext

aten = torch.ops.aten
log = logging.getLogger(__name__)

_GridLoop = tuple[int, LoopBounds, "int | ir.Value"]
"""A grid dim's block id, bounds and trip count."""


def build_phase_body(
    ctx: BuildContext, root_positions: list[int], outputs: tuple[str, ...]
) -> list[ir.Value]:
    """Lower the root graphs at ``root_positions`` in order; return ``outputs``' values.

    Every written host tensor (``outputs``) starts as its function argument.
    """
    device_ir = ctx.host_function.device_ir
    for name in outputs:
        ctx.tensors.bind(name, ctx.param_to_value[name])
    for position in root_positions:
        _lower_root(
            ctx, device_ir.root_ids[position], list(device_ir.grid_block_ids[position])
        )
    return [ctx.tensors.value(name) for name in outputs]


def _lower_root(ctx: BuildContext, graph_id: int, grid_ids: list[int]) -> None:
    """A parallel ``scf.forall`` over the leading loops whose iterations write disjoint
    regions, the others in sequence inside; all in sequence if the first isn't one."""
    if len(set(grid_ids)) != len(grid_ids):
        raise UnsupportedOperationError(
            "nested tile loops of one block size",
            reason=(
                "both loops have one block id, from one block size or from one "
                "bounded by the other: their tiles would index with the inner "
                "loop's position"
            ),
            alternatives=[
                (
                    "hl.register_block_size for each loop, bounded by a tensor's size, "
                    "not by another block size"
                )
            ],
        )
    geometry = ctx.geometry
    bounds = [
        LoopBounds(ctx.sizes.value(bound.begin), ctx.sizes.value(bound.end), bound.step)
        for bound in (geometry.root_bounds[block_id] for block_id in grid_ids)
    ]
    trips = [_trip_count(bound) for bound in bounds]

    names = list(ctx.effects.writes(graph_id))
    accesses = ctx.effects.accesses(graph_id)
    owned = {name: _owned(ctx, name, accesses, grid_ids) for name in names}
    split = {
        name: _split_dims(ctx, name, accesses, grid_ids, bounds, owned[name])
        for name in names
    }
    unowned = [
        (name, block_id)
        for name in names
        if not _independent_programs(ctx, name, accesses) and split[name] is None
        for block_id in grid_ids
        if block_id not in {dim.block_id for dim in owned[name].values()}
    ]
    ctx.programs_dims = {
        name: _tensor_position_dims(ctx, name, accesses) | (split[name] or set())
        for name in names
    }
    graph = ctx.host_function.device_ir.graphs[graph_id].graph
    loops = list(zip(grid_ids, bounds, trips, strict=True))
    if not unowned:
        _emit_forall(ctx, graph, loops, [], names, owned)
        return
    # The leading loops whose iterations own all they store run in parallel, the others
    # in sequence inside, as ordered: an owned loop further in would have to move out.
    shared_ids = {block_id for _, block_id in unowned}
    count = next(i for i, block_id in enumerate(grid_ids) if block_id in shared_ids)
    if count:
        parallel, inner = loops[:count], loops[count:]
        regions = {
            name: _owned(ctx, name, accesses, grid_ids[:count]) for name in names
        }
        _emit_forall(ctx, graph, parallel, inner, names, regions)
        return
    _report_sequential(ctx, accesses, trips, [name for name, _ in unowned])
    _emit_sequential(ctx, graph, loops, names)


_GRID_PROGRAMS_ENV = "HELION_MLIR_GRID_PROGRAMS"
PROGRAMS_SHARED = "helion.programs_shared"


def _independent_programs(
    ctx: BuildContext, name: str, accesses: list[torch.fx.Node]
) -> bool:
    """Whether the grid's iterations share host tensor ``name`` as Helion's programs
    do: it is stored at positions read from a tensor, which no grid index can own.
    Helion's rule: the top-level grid's iterations have no order (only ``hl.barrier``
    orders the grid), so iterations that store the same element race, as in Triton.
    Each iteration then works on the whole of it along the dims it doesn't own, in
    place (``check_programs_in_place`` refuses a grid that bufferization would copy
    it in). ``HELION_MLIR_GRID_PROGRAMS=0`` runs such grids in order (for A/B checks)."""
    mine = _shareable(ctx, name, accesses)
    return mine is not None and _any_store_where_tensors_say(ctx, mine)


def _shareable(
    ctx: BuildContext, name: str, accesses: list[torch.fx.Node]
) -> list[torch.fx.Node] | None:
    """The accesses of host tensor ``name`` if the grid's iterations may share it as
    Helion's programs do: the target runs such grids in parallel, they aren't turned
    off (``HELION_MLIR_GRID_PROGRAMS=0``) and no access rewrites others' elements;
    else ``None``."""
    if not ctx.grid_programs:
        return None
    if os.environ.get(_GRID_PROGRAMS_ENV, "").strip().lower() in {"0", "false", "off"}:
        return None
    mine = [node for node in accesses if accessed_tensor(node) == name]
    if any(_rewrites_others(node) for node in mine):
        return None
    return mine


def _split_dims(
    ctx: BuildContext,
    name: str,
    accesses: list[torch.fx.Node],
    grid_ids: list[int],
    bounds: list[LoopBounds],
    owned: dict[int, OwnedDim],
) -> set[int] | None:
    """The dims of host tensor ``name`` that the grid loops it doesn't own split into
    disjoint ranges per iteration through inner tile loops (``disjoint_ranges``), one
    per loop; ``None`` unless every such loop has one. The iterations then share the
    tensor as Helion's programs do (in place, checked as for
    ``_independent_programs``); ``HELION_MLIR_GRID_PROGRAMS=0`` runs them in order."""
    mine = _shareable(ctx, name, accesses)
    if mine is None:
        return None
    rank = ir.RankedTensorType(ctx.tensors.value(name).type).rank
    owners = {dim.block_id for dim in owned.values()}
    dims: set[int] = set()
    for block_id, bound in zip(grid_ids, bounds, strict=True):
        if block_id in owners:
            continue
        dim = split_dim(ctx, mine, rank, block_id, bound)
        if dim is None:
            return None
        dims.add(dim)
    return dims or None


def _tensor_position_dims(
    ctx: BuildContext, name: str, accesses: list[torch.fx.Node]
) -> set[int]:
    """The dims of host tensor ``name`` its stores index at positions read from a
    tensor (an iteration stores one element or a tile there, never the whole dim)."""
    dims: set[int] = set()
    for node in accesses:
        if node.target is not hl_memory.store or accessed_tensor(node) != name:
            continue
        index_nodes = [item for item in node.args[1] if item is not None]
        for dim, index in enumerate(index_nodes):
            if isinstance(index, slice):
                continue
            if is_tensor_position(index) or (
                position_blocks(ctx.host_function, index) & ctx.tensor_bounds
            ):
                dims.add(dim)
    return dims


def _rewrites_others(node: torch.fx.Node) -> bool:
    """A store that writes back elements it doesn't store: one with ``extra_mask``,
    lowered as the tile's old values where the mask is off (``memory_ops.lower_store``,
    ``indexed_access._insert_where``). An element the mask turns off may be another
    iteration's, whose store this one would undo, so such a tensor keeps the grid in
    order. Stores without a mask write only their own elements (a partial tile its
    real part, a store under ``if`` the tile or nothing)."""
    if node.target is not hl_memory.store:
        return False
    mask = node.args[3] if len(node.args) > 3 else node.kwargs.get("extra_mask")
    return mask is not None


def _any_store_where_tensors_say(
    ctx: BuildContext, accesses: list[torch.fx.Node]
) -> bool:
    return any(
        stores_where_tensors_say(ctx.host_function, node, ctx.tensor_bounds)
        for node in accesses
    )


_reported_sequential: set[tuple[str, str]] = set()
"""Kernels and tensors warned about, so that one compiled for many configs warns once."""


def _report_sequential(
    ctx: BuildContext,
    accesses: list[torch.fx.Node],
    trips: list[int | ir.Value],
    names: list[str],
) -> None:
    """Say that a grid loop runs on one thread because its iterations don't own what
    they store in host tensors ``names``: a warning for each, unless the loop has one
    iteration or it stores at positions read from a tensor, whose order the kernel asks
    for. Each tensor is judged by its own accesses only."""
    if all(trip == 1 for trip in trips):
        return
    kernel = ctx.host_function.name
    for name in dict.fromkeys(names):
        own = [node for node in accesses if accessed_tensor(node) == name]
        if _any_store_where_tensors_say(ctx, own):
            log.info(
                "%s: the grid loop runs on one thread: it stores in '%s' at positions "
                "read from a tensor",
                kernel,
                name,
            )
            continue
        if (kernel, name) in _reported_sequential:
            continue
        _reported_sequential.add((kernel, name))
        log.warning(
            "%s: the grid loop runs on one thread, not in parallel: '%s' isn't indexed "
            "so that each iteration has its own part of it. Index a dim of it with "
            "every grid index itself (a tile, its .begin or .id, or the hl.grid "
            "index), in the same form in all its loads and stores; for one element per "
            "tile that is tile.id, not tile.begin // size. If only some loops can, they "
            "run in parallel where they are the first ones",
            kernel,
            name,
        )


def _owned(
    ctx: BuildContext, name: str, accesses: list[torch.fx.Node], grid_ids: list[int]
) -> dict[int, OwnedDim]:
    return owned_dims(
        ctx,
        [node for node in accesses if accessed_tensor(node) == name],
        ir.RankedTensorType(ctx.tensors.value(name).type).rank,
        grid_ids,
    )


def _trip_count(bound: LoopBounds) -> int | ir.Value:
    """``ceildiv(end - begin, step)``, static when both bounds are. A loop that goes
    down has the iterations of the one back up, 0 if its end isn't below its begin."""
    if bound.step < 0:
        up = LoopBounds(begin=bound.end, end=bound.begin, step=-bound.step)
        trips = _trip_count(up)
        if isinstance(trips, int):
            return max(trips, 0)
        zero = arith_d.ConstantOp(ir.IndexType.get(), 0).result
        return arith_d.maxsi(trips, zero)
    if isinstance(bound.begin, int) and isinstance(bound.end, int):
        return -(-(bound.end - bound.begin) // bound.step)
    operands: list[ir.Value] = []
    exprs = []
    for value in (bound.end, bound.begin):
        if isinstance(value, ir.Value):
            exprs.append(ir.AffineSymbolExpr.get(len(operands)))
            operands.append(value)
        else:
            exprs.append(ir.AffineConstantExpr.get(value))
    end, begin = exprs
    expr = ir.AffineExpr.get_ceil_div(
        end - begin, ir.AffineConstantExpr.get(bound.step)
    )
    return affine_d.AffineApplyOp(
        ir.AffineMap.get(0, len(operands), [expr]), operands
    ).result


def _positions(bound: LoopBounds) -> tuple[int | ir.Value, int | ir.Value]:
    """The range, its end excluded, that the loop's positions are in: ``begin`` and
    ``end``, or, going down, what is between them with ``begin`` and without ``end``."""
    if bound.step > 0:
        return bound.begin, bound.end

    def after(value: int | ir.Value) -> int | ir.Value:
        if isinstance(value, int):
            return value + 1
        expr = ir.AffineDimExpr.get(0) + 1
        return emit.affine_apply(expr, [value])

    return after(bound.end), after(bound.begin)


def _emit_forall(
    ctx: BuildContext,
    graph: torch.fx.Graph,
    loops: list[_GridLoop],
    inner: list[_GridLoop],
    names: list[str],
    owned: dict[str, dict[int, OwnedDim]],
) -> None:
    """``loops`` in parallel; in each iteration the ``inner`` ones, in sequence."""
    grid_ids, bounds, trips = (list(column) for column in zip(*loops, strict=True))
    rank = len(grid_ids)
    forall = scf_d.ForallOp(
        [0] * rank,
        trips,
        [1] * rank,
        shared_outs=[ctx.tensors.value(name) for name in names],
    )
    ctx.programs_shared = set(_mark_shared(grid_ids, names, owned))
    for name in ctx.programs_shared:
        ctx.programs_shared_all.setdefault(name, set()).update(
            ctx.programs_dims.get(name, ())
        )
    with ir.InsertionPoint(forall.body):
        for block_id, bound, trip_iv in zip(
            grid_ids, bounds, forall.induction_variables, strict=True
        ):
            _bind_grid_iv(ctx, block_id, bound, trip_iv)
        shared = dict(zip(names, forall.inner_iter_args, strict=True))
        regions = {
            name: _owned_region(ctx, name, shared[name], owned[name]) for name in names
        }
        region_values = {
            name: emit.extract_slice(shared[name], *regions[name]) for name in names
        }
        partial = _versioned(ctx, grid_ids)
        values = _lower_tile(ctx, graph, inner, region_values, owned, partial)
        in_parallel = scf_d.InParallelOp()
        with ir.InsertionPoint(in_parallel.block):
            for name, value in zip(names, values, strict=True):
                emit.parallel_insert_slice(value, shared[name], *regions[name])
    ctx.programs_shared = set()
    for name, result in zip(names, forall.results, strict=True):
        ctx.tensors.bind(name, result)


def _versioned(ctx: BuildContext, grid_ids: list[int]) -> list[int]:
    """The grid dims whose tile is versioned on being full (``_lower_tile``): those
    that may be partial, unless the iterations share a tensor. Each version would take
    the shared region as a value of its own, which bufferization copies in and writes
    back whole, undoing the others' stores."""
    if ctx.programs_shared:
        return []
    return [block_id for block_id in grid_ids if block_id in ctx.block_id_to_valid]


def _mark_shared(
    grid_ids: list[int],
    names: list[str],
    owned: dict[str, dict[int, OwnedDim]],
) -> list[str]:
    """The shared outputs no iteration owns all of: their entry arguments are marked
    (``check_programs_in_place`` checks they stay in place in every forall)."""
    positions = [
        position
        for position, name in enumerate(names)
        if not set(grid_ids) <= {dim.block_id for dim in owned[name].values()}
    ]
    return [names[position] for position in positions]


def _lower_tile(
    ctx: BuildContext,
    graph: torch.fx.Graph,
    inner: list[_GridLoop],
    region_values: dict[str, ir.Value],
    owned: dict[str, dict[int, OwnedDim]],
    partial: list[int],
) -> list[ir.Value]:
    """Lower one forall iteration on ``region_values``, the regions it owns of
    the tensors it writes; their final values.

    A tile that may be partial along ``partial`` grid dims is versioned on being
    full, one dim at a time: a full tile is lowered with static sizes (no padded
    loads or masked stores), only a partial one with Helion's tile mask. Every
    version works on the same region values, so they stay in place.
    """
    if not partial:
        for name, value in region_values.items():
            ctx.tensors.bind(name, value, owned[name])
        _emit_sequential(ctx, graph, inner, list(region_values))
        return [ctx.tensors.value(name) for name in region_values]
    block_id, rest = partial[0], partial[1:]
    valid = ctx.block_id_to_valid[block_id]
    tile = ctx.geometry.tile_extent(block_id)
    is_full = arith_d.cmpi(arith_d.CmpIPredicate.eq, valid, ctx.index_const(tile))
    if_op = scf_d.IfOp(
        is_full, [value.type for value in region_values.values()], has_else=True
    )
    with ir.InsertionPoint(if_op.then_block):
        ctx.bind_loop(
            block_id,
            ctx.block_id_to_iv[block_id],
            ctx.block_id_to_bounds[block_id],
            span=tile,
        )
        # The full version's regions have the tile's static extent: its stores
        # then overwrite them whole and bufferize in place.
        full_values = {
            name: _cast_dims(value, owned[name], block_id, tile, valid)
            for name, value in region_values.items()
        }
        results = _lower_tile(ctx, graph, inner, full_values, owned, rest)
        scf_d.YieldOp(
            [
                tensor_d.CastOp(value.type, result).result
                if result.type != value.type
                else result
                for result, value in zip(results, region_values.values(), strict=True)
            ]
        )
    ctx.block_id_to_valid[block_id] = valid
    with ir.InsertionPoint(if_op.else_block):
        scf_d.YieldOp(_lower_tile(ctx, graph, inner, region_values, owned, rest))
    return list(if_op.results)


def _cast_dims(
    value: ir.Value,
    owned: dict[int, OwnedDim],
    block_id: int,
    extent: int,
    valid: ir.Value,
) -> ir.Value:
    """``value`` (a region) cast to the static ``extent`` along its dynamic dims
    that tile ``block_id`` and whose size is the tile's ``valid`` size itself
    (``value`` itself if there are none).

    A full tile (``valid`` = ``extent``) fills exactly those dims. A dim whose
    size is clamped to the tensor (an output shorter than the loop: the region
    is ``min(valid, size - offset)``) may be shorter even then, and is left
    dynamic: cast, its store would write past the tensor.
    """
    value_type = ir.RankedTensorType(value.type)
    shape = list(value_type.shape)
    for dim, owner in owned.items():
        if (
            owner.block_id == block_id
            and not owner.point
            and shape[dim] == ir.ShapedType.get_dynamic_size()
            and _region_size(value, dim) == valid
        ):
            shape[dim] = extent
    if shape == list(value_type.shape):
        return value
    cast_type = ir.RankedTensorType.get(shape, value_type.element_type)
    return tensor_d.CastOp(cast_type, value).result


def _region_size(value: ir.Value, dim: int) -> ir.Value | None:
    """The dynamic size of dim ``dim`` of the ``tensor.extract_slice`` that
    ``value`` is (through ``tensor.cast``s), ``None`` if it is static or
    ``value`` is no such slice."""
    while isinstance(value, ir.OpResult) and value.owner.name == "tensor.cast":
        value = value.owner.operands[0]
    if not isinstance(value, ir.OpResult) or value.owner.name != "tensor.extract_slice":
        return None
    slice_op = value.owner
    static = list(ir.DenseI64ArrayAttr(slice_op.attributes["static_sizes"]))
    # A rank-reducing slice's result dims are not its size list's dims.
    if len(static) != ir.RankedTensorType(value.type).rank:
        return None
    if static[dim] != ir.ShapedType.get_dynamic_size():
        return None
    # operandSegmentSizes: source, offsets, sizes, strides.
    segments = list(ir.DenseI32ArrayAttr(slice_op.attributes["operandSegmentSizes"]))
    start = sum(segments[:2])
    sizes = list(slice_op.operands[start : start + segments[2]])
    dynamic_index = sum(
        1 for size in static[:dim] if size == ir.ShapedType.get_dynamic_size()
    )
    return sizes[dynamic_index]


def _emit_sequential(
    ctx: BuildContext,
    graph: torch.fx.Graph,
    loops: list[_GridLoop],
    names: list[str],
) -> None:
    """One ``scf.for`` per grid dim carrying the written tensors (their regions in a
    parallel loop)."""
    if not loops:
        ctx.lower_graph(graph)
        return
    (block_id, bound, trip), *rest = loops
    for_op = scf_d.ForOp(
        ctx.index_const(0),
        ctx.as_index(trip),
        ctx.index_const(1),
        iter_args=[ctx.tensors.value(name) for name in names],
    )
    with ir.InsertionPoint(for_op.body):
        _bind_grid_iv(ctx, block_id, bound, for_op.induction_variable)
        for name, arg in zip(names, for_op.inner_iter_args, strict=True):
            ctx.tensors.rebind(name, arg)
        _emit_sequential(ctx, graph, rest, names)
        scf_d.YieldOp([ctx.tensors.value(name) for name in names])
    for name, result in zip(names, for_op.results, strict=True):
        ctx.tensors.rebind(name, result)


def _bind_grid_iv(
    ctx: BuildContext, block_id: int, bound: LoopBounds, trip_iv: ir.Value
) -> None:
    ctx.block_id_to_trip_iv[block_id] = trip_iv
    ctx.bind_loop(
        block_id,
        _tile_offset(trip_iv, bound.begin, bound.step),
        _positions(bound),
    )


def _tile_offset(trip_iv: ir.Value, begin: int | ir.Value, step: int) -> ir.Value:
    """Absolute tile offset ``begin + trip_iv * step`` for a normalized loop IV."""
    if isinstance(begin, int) and begin == 0 and step == 1:
        return trip_iv
    scaled = ir.AffineExpr.get_mul(
        ir.AffineDimExpr.get(0), ir.AffineConstantExpr.get(step)
    )
    if isinstance(begin, ir.Value):
        expr = ir.AffineExpr.get_add(scaled, ir.AffineSymbolExpr.get(0))
        return affine_d.AffineApplyOp(
            ir.AffineMap.get(1, 1, [expr]), [trip_iv, begin]
        ).result
    expr = ir.AffineExpr.get_add(scaled, ir.AffineConstantExpr.get(begin))
    return affine_d.AffineApplyOp(ir.AffineMap.get(1, 0, [expr]), [trip_iv]).result


def _owned_region(
    ctx: BuildContext, name: str, tensor: ir.Value, owned: dict[int, OwnedDim]
) -> tuple[list[ir.Value], list[emit.Size]]:
    """Offsets and sizes of one iteration's region of host tensor ``name``: the
    real part of its tile along owned dims, everything elsewhere."""
    offsets: list[ir.Value] = []
    sizes: list[emit.Size] = []
    for dim in range(ir.RankedTensorType(tensor.type).rank):
        extent = ctx.sizes.extent(tensor, dim, name)
        owner = owned.get(dim)
        if owner is None:
            offsets.append(ctx.index_const(0))
            sizes.append(extent)
        elif owner.point:
            offsets.append(scalar_tile_value(ctx, owner.block_id, owner.kind))
            sizes.append(1)
        else:
            offset, size, _ = tile_window(ctx, owner.block_id, 0, extent)
            offsets.append(offset)
            sizes.append(size)
    return offsets, sizes


@lowers(tracing_ops._for_loop, tracing_ops._for_loop_step)
def lower_nested_for_loop(ctx: BuildContext, node: torch.fx.Node) -> emit.Results:
    """Lower a (possibly multi-dimensional) nested ``_for_loop``/``_for_loop_step``
    to one ``scf.for`` per block id.

    ``_for_loop(graph_id, begin, end, args[, step])``: the body graph's
    placeholders are ``args``. Each ``scf.for`` carries the variables the body
    assigns, then the host tensors it writes. Block ids come from the loop's
    ``ForLoopGraphInfo``.
    """
    graph_id, args = node.args[0], node.args[3]
    body = ctx.host_function.device_ir.graphs[graph_id].graph
    block_ids = loop_block_ids(ctx.host_function, node)
    bounds = ctx.geometry.loop_bounds(node, block_ids)
    inputs = [ctx.get_value(arg) for arg in args]
    positions = carried_positions(node, args, body)
    names = list(ctx.effects.writes(graph_id))
    running = _running_nodes(ctx, positions, body)
    contraction = _has_contraction(ctx, body)
    cheap_copy = (
        ctx.loops_over_lanes and not contraction and _partial_loops(ctx, node) == 1
    )
    runtime = [
        not (isinstance(bound.begin, int) and isinstance(bound.end, int))
        for bound in bounds
    ]

    def emit_loop(
        level: int,
        begin: int | ir.Value,
        end: int | ir.Value,
        carried: list[ir.Value],
    ) -> list[ir.Value]:
        bound = LoopBounds(begin=begin, end=end, step=bounds[level].step)
        down = bound.step < 0
        # ``scf.for`` only goes up: going down, it counts the iterations. A lower bound
        # that is a value counts from 0, too, with the offset in the body.
        moved = isinstance(begin, ir.Value) and not down
        first = ctx.index_const(0) if moved or down else ctx.as_index(begin)
        if down:
            last = ctx.as_index(_trip_count(bound))
        elif moved:
            last = arith_d.SubIOp(ctx.as_index(end), begin).result
        else:
            last = ctx.as_index(end)
        for_op = scf_d.ForOp(
            first,
            last,
            ctx.index_const(1 if down else bound.step),
            iter_args=[*carried, *(ctx.tensors.value(name) for name in names)],
        )
        count = len(carried)
        block_args = list(for_op.inner_iter_args)
        with ir.InsertionPoint(for_op.body):
            offset = for_op.induction_variable
            if down:
                offset = _tile_offset(offset, begin, bound.step)
            elif moved:
                offset = arith_d.AddIOp(begin, offset).result
        with (
            ir.InsertionPoint(for_op.body),
            ctx.enter_for_loop(
                block_ids[level],
                offset,
                _positions(bound),
                _enclosing_span(ctx, block_ids[level]),
            ),
        ):
            _refuse_sizes_by_number(ctx, block_ids[level], body)

            def lower_body() -> list[ir.Value]:
                for name, arg in zip(names, block_args[count:], strict=True):
                    ctx.tensors.rebind(name, arg)
                yields = emit_level(level + 1, block_args[:count])
                return [*yields, *(ctx.tensors.value(name) for name in names)]

            versioned = (
                runtime[level]
                and not down
                and bound.step > 1
                and block_ids[level] not in ctx.tensor_bounds
                and not ctx.whole_tiles
                and contraction
            )
            scf_d.YieldOp(
                _whole_version(ctx, block_ids[level], block_args, lower_body)
                if versioned
                else lower_body()
            )
        results = list(for_op.results)
        for name, result in zip(names, results[count:], strict=True):
            ctx.tensors.rebind(name, result)
        return results[:count]

    def emit_level(level: int, carried: list[ir.Value]) -> list[ir.Value]:
        if level == len(block_ids):
            return lower_subgraph(ctx, body, with_carried(inputs, positions, carried))
        begin = _resolve_loop_bound(ctx, node, bounds[level].begin)
        end = _resolve_loop_bound(ctx, node, bounds[level].end)
        step = bounds[level].step
        # Whole tiles first, as if no tile were partial: only the partial one is padded
        # and stored in part. A running value is updated in place then, too. The body is
        # there twice, so others are split only if nothing else in them is partial.
        whole_end = (
            _whole_tiles_end(begin, end, step)
            if any(tile_dims(ctx, old, block_ids[level]) for old in running)
            or (cheap_copy and not ctx.block_id_to_valid)
            else end
        )
        if whole_end is not end:
            carried = emit_loop(level, begin, whole_end, carried)
            begin = whole_end
        return emit_loop(level, begin, end, carried)

    return emit.Results(emit_level(0, [inputs[position] for position in positions]))


def _whole_version(
    ctx: BuildContext,
    block_id: int,
    carried: list[ir.Value],
    lower_body: Callable[[], list[ir.Value]],
) -> list[ir.Value]:
    """The body of a loop with runtime bounds whose last tile may be partial, in two
    versions: one for a whole tile inside every tensor it indexes, lowered with the
    tile's static size (no padded loads, no clamped stores), and the other one for
    any tile. A contraction in the body otherwise pads its operands' tiles on every
    step. ``carried`` are the loop's iteration values, whose types both versions
    yield. One version where the tile is never partial, or where an extent the
    whole tile must stay within is known only inside the body."""
    valid = ctx.block_id_to_valid.get(block_id)
    if valid is None:
        return lower_body()
    tile = ctx.geometry.tile_extent(block_id)
    offset = ctx.block_id_to_iv[block_id]
    types = [value.type for value in carried]
    placeholder = arith_d.ConstantOp(ir.IntegerType.get_signless(1), 1)
    if_op = scf_d.IfOp(placeholder.result, types, has_else=True)
    checks: list[tuple[int | ir.Value, int]] = []
    ctx.whole_tiles[block_id] = checks
    del ctx.block_id_to_valid[block_id]
    try:
        with ir.InsertionPoint(if_op.then_block):
            scf_d.YieldOp(_cast_to(lower_body(), types))
    finally:
        del ctx.whole_tiles[block_id]
        ctx.block_id_to_valid[block_id] = valid
    with ir.InsertionPoint(if_op):
        extents = [
            (_before(ctx, extent, if_op), bias)
            for extent, bias in dict.fromkeys(checks)
        ]
    if any(extent is None for extent, _ in extents):
        if_op.operation.erase()
        placeholder.operation.erase()
        return lower_body()
    with ir.InsertionPoint(if_op.else_block):
        scf_d.YieldOp(_cast_to(lower_body(), types))
    with ir.InsertionPoint(if_op):
        condition = arith_d.cmpi(
            arith_d.CmpIPredicate.eq, ctx.as_index(valid), ctx.index_const(tile)
        )
        for extent, bias in extents:
            last = arith_d.addi(offset, ctx.index_const(bias + tile))
            inside = arith_d.cmpi(arith_d.CmpIPredicate.sle, last, ctx.as_index(extent))
            condition = arith_d.andi(condition, inside)
    if_op.operation.operands[0] = condition
    placeholder.operation.erase()
    return list(if_op.results)


def _before(
    ctx: BuildContext, extent: int | ir.Value, op: ir.OpView
) -> int | ir.Value | None:
    """``extent``, or an equal value defined before ``op`` (at the insertion point)
    for one defined in its regions: the size of a dim of a value from before it,
    through the dynamic sizes of an expanded shape. ``None`` if there is none."""
    if not _inside(extent, op):
        return extent
    owner = extent.owner
    if not isinstance(owner, ir.Block) and owner.name == "tensor.dim":
        source, index = owner.operands
        dim = ctx.index_facts(index)
        if dim.low is None or dim.low != dim.high:
            return None
        position = dim.low
        if _inside(source, op):
            expand = source.owner
            if isinstance(expand, ir.Block) or expand.name != "tensor.expand_shape":
                return None
            static = list(
                ir.DenseI64ArrayAttr(expand.attributes["static_output_shape"])
            )
            if static[position] != ir.ShapedType.get_dynamic_size():
                return static[position]
            dynamic = sum(
                1
                for size in static[:position]
                if size == ir.ShapedType.get_dynamic_size()
            )
            return _before(ctx, expand.operands[1 + dynamic], op)
        return tensor_d.DimOp(source, ctx.index_const(position)).result
    return None


def _inside(value: int | ir.Value, op: ir.OpView) -> bool:
    """Whether ``value`` is defined in one of ``op``'s regions."""
    if isinstance(value, int):
        return False
    owner = value.owner
    current = owner.owner if isinstance(owner, ir.Block) else owner
    while current is not None:
        current = current.operation
        if current == op.operation:
            return True
        current = current.parent
    return False


def _cast_to(values: list[ir.Value], types: list[ir.Type]) -> list[ir.Value]:
    return [
        value if value.type == type_ else tensor_d.CastOp(type_, value).result
        for value, type_ in zip(values, types, strict=True)
    ]


def _running_nodes(
    ctx: BuildContext, positions: list[int], body: torch.fx.Graph
) -> list[torch.fx.Node]:
    """The placeholders of the running values: the body's new value reads the old one.
    Their new values are in ``ctx.running``."""
    placeholders = list(body.find_nodes(op="placeholder"))
    (outputs,) = next(iter(body.find_nodes(op="output"))).args
    outputs = outputs if isinstance(outputs, (list, tuple)) else [outputs]
    running: list[torch.fx.Node] = []
    for position, output in zip(positions, outputs, strict=True):
        seen: set[torch.fx.Node] = set()
        stack = [output]
        while stack:
            current = stack.pop()
            # Only its sizes, as a load's tile extents, aren't the old value.
            if current not in seen and current.target is not aten.sym_size.int:
                seen.add(current)
                stack.extend(current.all_input_nodes)
        if placeholders[position] in seen:
            running.append(placeholders[position])
            if output is not running[-1]:
                ctx.running.setdefault(output, running[-1])
    return running


def _refuse_sizes_by_number(
    ctx: BuildContext, block_id: int, body: torch.fx.Graph
) -> None:
    """Refuse a running value of a partial tile that only a number ties to it: the trace
    has put the number in place of the tile's symbol, so nothing tells its padding."""
    if block_id not in ctx.block_id_to_valid or any(
        tile_dims(ctx, node, block_id) for node in body.nodes
    ):
        return
    tile = ctx.geometry.tile_extent(block_id)
    for new, old in ctx.running.items():
        if (
            old.graph is body
            and isinstance(old.meta["val"], torch.Tensor)
            and any(isinstance(x, int) and x == tile for x in old.meta["val"].shape)
            and not _adds_loads(new, old)
        ):
            raise UnsupportedOperationError(
                "a running value sized by a number over a partial tile",
                reason=(
                    f"its dim of {tile} isn't tied to the loop's tile, so the "
                    "tile's padding can't be kept out of it"
                ),
                alternatives=[
                    "the size from hl.register_block_size, for both",
                    "block sizes that divide the sizes they tile, with static_shapes=True",
                ],
            )


def _adds_loads(new: torch.fx.Node, old: torch.fx.Node) -> bool:
    """Whether ``new`` is ``old`` and a load or a product of two: its padding is 0."""
    args, kwargs = original_args(new)
    if new.target is not aten.add.Tensor or kwargs:
        return False
    terms = [
        x.args[0] if getattr(x, "target", None) is tracing_ops._new_var else x
        for x in args
    ]
    term = terms[terms[0] is old]
    if old not in terms or not isinstance(term, torch.fx.Node):
        return False
    factors = original_args(term)[0] if term.target is aten.mul.Tensor else (term,)
    return all(
        getattr(factor, "target", None) is hl_memory.load
        and factor.meta["val"].shape == old.meta["val"].shape
        for factor in factors
    )


def _has_contraction(ctx: BuildContext, body: torch.fx.Graph) -> bool:
    """Whether ``body`` or one nested in it has a contraction or inlined MLIR, of which
    a second copy takes too long to compile."""
    graphs = ctx.host_function.device_ir.graphs
    return any(
        node in ctx.contractions.roots
        or node.target is _inline_mlir
        or any(_has_contraction(ctx, graphs[i].graph) for i in subgraph_ids(node))
        for node in body.nodes
    )


def _partial_loops(ctx: BuildContext, node: torch.fx.Node) -> int:
    """How many loops may have a partial tile, of the one that ``node`` is and those in
    the graphs it runs."""
    count = 0
    if is_loop_node(node):
        block_ids = loop_block_ids(ctx.host_function, node)
        for bound in ctx.geometry.loop_bounds(node, block_ids):
            static = isinstance(bound.begin, int) and isinstance(bound.end, int)
            if bound.step > 1:
                count += not static or (bound.end - bound.begin) % bound.step != 0
    graphs = ctx.host_function.device_ir.graphs
    return count + sum(
        _partial_loops(ctx, inner)
        for graph_id in subgraph_ids(node)
        for inner in graphs[graph_id].graph.nodes
    )


def _whole_tiles_end(
    begin: int | ir.Value, end: int | ir.Value, step: int
) -> int | ir.Value:
    """Where the loop's whole tiles end: ``end`` itself unless both bounds are static
    and the last tile is partial, but not the only one. Runtime bounds stay one loop: a
    loop with no trip has to stay so, and ``tile.count`` counts that loop's tiles. Single
    positions, and loops that go down, have no partial tile."""
    if step <= 1:
        return end
    if isinstance(begin, int) and isinstance(end, int) and begin < end:
        whole = begin + (end - begin) // step * step
        return end if whole in (begin, end) else whole
    return end


def _enclosing_span(ctx: BuildContext, block_id: int) -> int | None:
    """The static width of the enclosing tile a loop over one tile's range spans,
    if that tile is full (its loop has no partial tile)."""
    enclosing = ctx.geometry.enclosing_tiles.get(block_id)
    if enclosing is None or enclosing not in ctx.block_id_to_iv:
        return None
    if enclosing in ctx.block_id_to_valid:
        return None
    return ctx.geometry.tile_extent(enclosing)


def _resolve_loop_bound(
    ctx: BuildContext,
    node: torch.fx.Node,
    source: object,
) -> int | ir.Value:
    """Resolve a ``_for_loop`` begin/end (an int or an FX node) to a static int
    or an index value.

    A runtime scalar carrying a size resolves through ``ctx.sizes``, so a loop
    over a tensor's extent shares that extent's value.
    """
    if isinstance(source, int):
        return source
    value = None
    if isinstance(source, torch.fx.Node):
        meta_val = source.meta.get("val")
        if (
            source.target is tracing_ops._get_symnode
            and source.args[0] in ctx.scalars
            and isinstance(meta_val, torch.SymInt)
        ):
            return ctx.sizes.value(meta_val)
        value = ctx.get_value(source)
        if is_tensor_position(source) and value is not None:
            return _tensor_bound(ctx, source, value)
    if value is None:
        raise NodeLoweringError(
            node,
            reason=f"Unsupported loop bound: {source!r}",
            recovery_hint="Ensure loop bounds are integer constants or scalar tensor values",
        )
    return ctx.cast_to_index(value)


def _tensor_bound(
    ctx: BuildContext, source: torch.fx.Node, value: ir.Value
) -> ir.Value:
    """A bound read from a tensor, or computed from one. Accesses in the loop stay
    inside of their tensors (:mod:`.tensor_positions`); a range that ends before it
    begins has no iteration."""
    if not ctx.loops_over_lanes:
        raise UnsupportedOperationError(
            "a loop bound read from a tensor",
            reason="this target has no loops over single lanes",
        )
    if source.meta["val"].numel() != 1:
        raise UnsupportedOperationError(
            "a loop bound read from a tensor", reason="it has more than one element"
        )
    require_integers(source)
    return emit.cast_scalar(scalar_of(ctx, value), ir.IndexType.get())
