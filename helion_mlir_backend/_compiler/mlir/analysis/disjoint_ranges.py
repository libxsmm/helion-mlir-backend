"""Grid iterations that access disjoint ranges of a tensor through inner tile loops.

A grid loop whose iterations each take their own range of a tensor's dim through an
inner tile loop (``hl.tile(p.begin * half, half + p.begin * (m - half))``: one half of
the rows per iteration) doesn't index that dim with the grid index itself, so the
ownership rule (``tensor_state.owned_dims``) doesn't see that the iterations write
disjoint rows. This analysis proves it from the inner loop's bounds, as expressions
of the grid position and of tensor sizes, or finds nothing:

- every access of the tensor indexes the dim with a tile of an inner ``hl.tile``
  loop (no offset), and all those loops have the same bounds ``begin(u)``, ``end(u)``
  of the grid position ``u`` (its tile's begin, or the ``hl.grid`` index) and of
  tensor sizes only;
- for consecutive positions ``u`` and ``v``: ``end(u) <= begin(v)`` and
  ``begin(u) <= begin(v)``. Then a later iteration's range starts at or past every
  earlier one's end, empty ranges included.

The inequalities are shown per pair of consecutive positions when the grid's trip
count is a small constant (the expressions then often cancel exactly), else for a
symbolic position; a difference is shown non-negative from facts of its terms
(``index_facts.expr_facts``: sizes aren't negative). Anything not shown is no proof.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import sympy
import torch

from ..support import resolve_index_descriptor
from .geometry import LOOP_TARGETS
from .geometry import loop_block_ids
from .index_facts import IndexFacts
from .index_facts import expr_facts

if TYPE_CHECKING:
    from ..build_context import BuildContext
    from .geometry import LoopBounds

_MAX_PAIRS = 256
"""Grids with more iterations are shown for a symbolic position only."""


def split_dim(
    ctx: BuildContext,
    accesses: list[torch.fx.Node],
    rank: int,
    grid_id: int,
    bound: LoopBounds,
) -> int | None:
    """A dim of the tensor that ``accesses`` (all its loads and stores in the grid's
    graph) take in disjoint ranges per iteration of grid loop ``grid_id`` (bounds
    ``bound``, resolved), or ``None``."""
    for dim in range(rank):
        ranges = {_range(ctx, node, dim) for node in accesses}
        if len(ranges) != 1 or None in ranges:
            continue
        ((begin, end),) = ranges
        if _disjoint(ctx, begin, end, grid_id, bound):
            return dim
    return None


def _range(
    ctx: BuildContext, node: torch.fx.Node, dim: int
) -> tuple[sympy.Expr, sympy.Expr] | None:
    """The bounds of the inner tile loop whose tile indexes ``dim`` of the access
    ``node``, as size expressions; ``None`` if it is indexed otherwise."""
    index_nodes = [item for item in node.args[1] if item is not None]
    if dim >= len(index_nodes) or isinstance(index_nodes[dim], slice):
        return None
    descriptor = resolve_index_descriptor(ctx, index_nodes[dim])
    if descriptor.block_id is None or descriptor.bias or descriptor.is_scalar:
        return None
    ranges = set()
    for loop_node, position in _loops_of(ctx, descriptor.block_id):
        if loop_node.target is not LOOP_TARGETS[0]:
            return None  # A loop with a step of its own.
        bounds = (loop_node.args[1][position], loop_node.args[2][position])
        ranges.add(tuple(_expr(ctx, value) for value in bounds))
    # Loops of one block size share its block id: they must have the same bounds.
    if len(ranges) != 1:
        return None
    ((begin, end),) = ranges
    if begin is None or end is None:
        return None
    return begin, end


def _loops_of(ctx: BuildContext, block_id: int) -> list[tuple[torch.fx.Node, int]]:
    """The loop nodes over ``block_id``, each with the block id's position in it."""
    hf = ctx.host_function
    loops = []
    for graph_info in hf.device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.target not in LOOP_TARGETS:
                continue
            block_ids = loop_block_ids(hf, node)
            if block_id in block_ids:
                loops.append((node, block_ids.index(block_id)))
    return loops


def _expr(ctx: BuildContext, value: object) -> sympy.Expr | None:
    if isinstance(value, int):
        return sympy.Integer(value)
    meta = value.meta.get("val") if isinstance(value, torch.fx.Node) else value
    if isinstance(meta, int):
        return sympy.Integer(meta)
    if not isinstance(meta, torch.SymInt):
        return None
    return ctx.sizes.expr(meta)


def _disjoint(
    ctx: BuildContext,
    begin: sympy.Expr,
    end: sympy.Expr,
    grid_id: int,
    bound: LoopBounds,
) -> bool:
    position = None
    for symbol in begin.free_symbols | end.free_symbols:
        info = ctx.symbol_info(symbol)
        if info is None:
            if ctx.size_facts(symbol).low is None:
                return False
            continue
        if info[0] != grid_id or info[1] not in ("grid", "tile_begin"):
            return False
        if position not in (None, symbol):
            return False
        position = symbol
    if position is None:
        return False  # Every iteration has the same range.
    if not isinstance(bound.begin, int) or bound.step <= 0:
        return False

    def at(expr: sympy.Expr, value: sympy.Expr) -> sympy.Expr:
        return sympy.expand(expr.xreplace({position: value}))

    def facts(symbol: sympy.Symbol) -> IndexFacts:
        if symbol == trip:
            return IndexFacts(low=0)
        return ctx.size_facts(symbol)

    def not_negative(expr: sympy.Expr) -> bool:
        low = expr_facts(expr, facts).low
        return low is not None and low >= 0

    trip = sympy.Dummy("trip", integer=True)
    trips = _static_trips(bound)
    if trips is not None and trips <= _MAX_PAIRS:
        pairs = [
            (bound.begin + bound.step * i, bound.begin + bound.step * (i + 1))
            for i in range(trips - 1)
        ]
    else:
        here = bound.begin + bound.step * trip
        pairs = [(here, here + bound.step)]
    return all(
        not_negative(at(begin, sympy.sympify(v)) - at(end, sympy.sympify(u)))
        and not_negative(at(begin, sympy.sympify(v)) - at(begin, sympy.sympify(u)))
        for u, v in pairs
    )


def _static_trips(bound: LoopBounds) -> int | None:
    if isinstance(bound.begin, int) and isinstance(bound.end, int):
        return max(-(-(bound.end - bound.begin) // bound.step), 0)
    return None
