"""Kernel calling convention: the host tensors and runtime scalars device code uses.

A tensor ref is named by its ``_host_tensor`` name, which is the host expression
that produces it (``x``, ``out``, ``self.weight``). Refs are ordered declared tensor
parameters first (declaration order), then other host tensors in first-use order.
A ref written anywhere is ``inout``; every other ref is ``in``. A read-only host
view of a declared parameter holding the same elements in the same order (a
reshape) is not a ref: it lowers to a reshape of that parameter. Any other view
(a slice, a transpose) is a ref of its own, which the host code computes.

Runtime scalars are symbolic ints/floats/bools with a host origin (non-constexpr scalar
parameters); Helion keys them by type only, so their values are call arguments. So are
the sizes that a phase uses of tensors it doesn't access (:func:`size_at_launch`), which
its lowering finds.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from dataclasses import field
import itertools
from typing import TYPE_CHECKING
from typing import NamedTuple

import helion.language._tracing_ops as tracing_ops
import helion.language.memory_ops as memory_ops
import torch
import torch.fx
from torch.fx.experimental.symbolic_shapes import statically_known_true

from ..host_code import names_at_launch
from ..support.block_ids import SCALAR_SYMBOL_KINDS
from ..support.block_ids import block_id_from_key
from ..support.block_ids import symbol_origin_info
from ..support.errors import UnsupportedOperationError
from ..support.index_meta import resolve_index_descriptor
from .geometry import is_loop_node
from .geometry import loop_block_ids
from .tensor_effects import accessed_tensor
from .tensor_effects import host_tensor_name
from .tensor_effects import subgraph_ids

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping

    from helion._compiler.host_function import HostFunction
    import sympy

    from ..build_context import BuildContext
    from .tensor_effects import TensorEffects


@dataclass(frozen=True)
class TensorRef:
    name: str
    fake: torch.Tensor
    written: bool
    tensor_param: int | None
    """Position among the kernel's tensor parameters, if the ref is one."""


@dataclass(frozen=True)
class ScalarArg:
    key: str
    """The ``_get_symnode`` key device code uses."""
    host_expr: str
    dtype: torch.dtype
    expr: object = None
    """The ``sympy`` expression an int scalar carries (a size source)."""
    is_size: bool = False
    """It is a tensor's size, so it isn't negative."""


@dataclass(frozen=True)
class PhaseSignature:
    root_positions: tuple[int, ...]
    ins: tuple[str, ...]
    inouts: tuple[str, ...]
    scalars: tuple[str, ...]


@dataclass(frozen=True)
class KernelSignature:
    refs: dict[str, TensorRef]
    scalars: dict[str, ScalarArg]
    aliases: dict[str, str]
    """Read-only host reshapes of a declared parameter -> that parameter."""
    phases: tuple[PhaseSignature, ...]

    @property
    def inouts(self) -> list[TensorRef]:
        return [ref for ref in self.refs.values() if ref.written]

    @property
    def ins(self) -> list[TensorRef]:
        return [ref for ref in self.refs.values() if not ref.written]

    @classmethod
    def from_host_function(
        cls, hf: HostFunction, effects: TensorEffects
    ) -> KernelSignature:
        tensor_params = [
            name
            for name, value in hf.params.arguments.items()
            if isinstance(value, torch.Tensor)
        ]
        device_ir = hf.device_ir
        phase_nodes = [
            [
                node
                for position in phase.roots
                for node in _program_order(hf, device_ir.root_ids[position])
            ]
            for phase in device_ir.phases
        ]
        all_nodes = [node for nodes in phase_nodes for node in nodes]
        used = dict.fromkeys(
            name for node in all_nodes if (name := host_tensor_name(node)) is not None
        )
        written = _stored(all_nodes)
        scalars: dict[str, ScalarArg] = {}
        for node in all_nodes:
            if (scalar := _runtime_scalar(hf, node)) is not None:
                scalars.setdefault(scalar.key, scalar)

        aliases = {
            name: base
            for name in used
            if name not in tensor_params
            and name not in written
            and (base := _declared_base(hf, effects.fakes[name], tensor_params))
            and _same_elements(effects.fakes[name], hf.params.arguments[base])
        }
        ordered = [
            name for name in tensor_params if name in used or name in aliases.values()
        ]
        ordered += [
            name for name in used if name not in tensor_params and name not in aliases
        ]
        refs = {
            name: TensorRef(
                name,
                effects.fakes.get(name, hf.params.arguments.get(name)),
                name in written,
                tensor_params.index(name) if name in tensor_params else None,
            )
            for name in ordered
        }

        phases = []
        for phase, nodes in zip(device_ir.phases, phase_nodes, strict=True):
            touched = {
                aliases.get(name, name)
                for node in nodes
                if (name := host_tensor_name(node)) is not None
            }
            stored = _stored(nodes)
            keys = {
                node.args[0] for node in nodes if _runtime_scalar(hf, node) is not None
            }
            phases.append(
                PhaseSignature(
                    tuple(phase.roots),
                    tuple(n for n in refs if n in touched and n not in stored),
                    tuple(n for n in refs if n in stored),
                    tuple(key for key in scalars if key in keys),
                )
            )
        return cls(refs, scalars, aliases, tuple(phases))


@dataclass(frozen=True)
class ReadOrder:
    """What a kernel's reads see, by tensor name, in program order."""

    after: Mapping[str, frozenset[str]]
    """The written tensors stored before a read of this tensor: if they share
    elements with it, the read must see those stores."""
    same: Mapping[str, frozenset[str]]
    """The tensors stored by a root loop that also reads this tensor."""
    loops: Mapping[str, Mapping[str, frozenset[LoopDims]]] = field(default_factory=dict)
    """The written tensors that earlier iterations of a nested loop stored before a
    read of this tensor, at other elements if, for each :data:`LoopDims`, one of its
    pairs is the same dim of both tensors' elements."""


LoopDims = frozenset[tuple[int, int]]
"""Dims of a read and of a stored tensor that one loop runs over alike."""
_LoopPart = tuple[int, "str | None", int]
"""See :func:`_loop_part`."""


def read_order(
    hf: HostFunction, signature: KernelSignature, ctx: BuildContext
) -> ReadOrder:
    """The kernel's :class:`ReadOrder`, over its root loops in program order. A loop
    body that runs again reads what its earlier iterations stored."""
    after: dict[str, set[str]] = {}
    same: dict[str, set[str]] = {}
    in_loops: dict[str, dict[str, set[LoopDims]]] = {}
    written: set[str] = set()

    def base(name: str) -> str:
        return signature.aliases.get(name, name)

    def leading(load: _Access) -> tuple[_LoopPart | None, ...]:
        """The load's parts by dim of the tensor passed: a view's is its parameter."""
        if load.name not in signature.aliases:
            return load.parts
        param = signature.refs[base(load.name)].fake
        return load.parts[: equal_leading_dims(load.node, param, ctx)]

    def visit(graph_id: int, stored: set[str]) -> None:
        for node in hf.device_ir.graphs[graph_id].graph.nodes:
            if (name := accessed_tensor(node)) is not None:
                if node.target is memory_ops.store:
                    written.add(base(name))
                else:
                    after.setdefault(base(name), set()).update(written)
                    same.setdefault(base(name), set()).update(stored)
            loops, loads, stores = _run_again(hf, node, ctx)
            reads = {(base(load.name), leading(load)) for load in loads}
            writes = {(base(store.name), store.parts) for store in stores}
            for (read, parts), (other, stored_parts) in itertools.product(
                reads, writes
            ):
                if read == other:
                    continue
                dims = _loop_dims(loops, parts, stored_parts)
                if all(dims):
                    in_loops.setdefault(read, {}).setdefault(other, set()).update(dims)
                else:
                    after.setdefault(read, set()).add(other)
            for subgraph_id in subgraph_ids(node):
                visit(subgraph_id, stored)

    for root_id in hf.device_ir.root_ids:
        stored = set(map(base, _stored(list(_program_order(hf, root_id)))))
        visit(root_id, stored)
    return ReadOrder(
        {name: frozenset(names) for name, names in after.items()},
        {name: frozenset(names) for name, names in same.items()},
        {
            name: {other: frozenset(dims) for other, dims in others.items()}
            for name, others in in_loops.items()
        },
    )


def view_reads_after_stores(
    hf: HostFunction, signature: KernelSignature, ctx: BuildContext
) -> frozenset[torch.fx.Node]:
    """The loads of a parameter's host view (``KernelSignature.aliases``) that must see
    a store to the parameter in the same phase: they take the value the parameter has
    at the load, not the phase's first one, which every other load of the view takes.
    A later phase starts from the stored value."""
    if not signature.aliases:
        return frozenset()
    found: set[torch.fx.Node] = set()

    def check(load: torch.fx.Node, stores: list[torch.fx.Node]) -> None:
        param = signature.aliases.get(accessed_tensor(load))
        if any(
            accessed_tensor(store) == param and not _disjoint(load, store, ctx)
            for store in stores
        ):
            found.add(load)

    def visit(graph_id: int, stores: list[torch.fx.Node]) -> list[torch.fx.Node]:
        """Check the graph's reads after ``stores``; these and the graph's own."""
        for node in hf.device_ir.graphs[graph_id].graph.nodes:
            if accessed_tensor(node) is not None:
                if node.target is memory_ops.store:
                    stores = [*stores, node]
                else:
                    check(node, stores)
            loops, loads, again = _run_again(hf, node, ctx, signature.aliases)
            for load, store in itertools.product(loads, again):
                if signature.aliases.get(load.name) != store.name:
                    continue
                tensor = store.node.args[0].meta["val"]
                count = equal_leading_dims(load.node, tensor, ctx)
                if not all(
                    any(read == stored < count for read, stored in dims)
                    for dims in _loop_dims(loops, load.parts, store.parts)
                ):
                    check(load.node, [store.node])
            branches = []
            for subgraph_id in subgraph_ids(node):
                if node.target is tracing_ops._if:
                    branches.append(visit(subgraph_id, stores)[len(stores) :])
                else:
                    stores = visit(subgraph_id, stores)
            stores = [*stores, *(store for branch in branches for store in branch)]
        return stores

    for phase in hf.device_ir.phases:
        stores: list[torch.fx.Node] = []
        for position in phase.roots:
            stores = visit(hf.device_ir.root_ids[position], stores)
    return frozenset(found)


class _Access(NamedTuple):
    """A load or store in a loop, and which part of each dim an iteration accesses."""

    node: torch.fx.Node
    name: str
    parts: tuple[_LoopPart | None, ...]


def _run_again(
    hf: HostFunction,
    node: torch.fx.Node,
    ctx: BuildContext,
    views: Mapping[str, str] | None = None,
) -> tuple[list[int | None], list[_Access], list[_Access]]:
    """The loads and the stores that the loop or ``while`` at ``node`` runs again, its
    condition's too: an iteration's loads come after the earlier ones' stores. Before
    them, the block ids it repeats them over (``None``: a ``while``). An ``if`` runs its
    branches once, a loop of one iteration its body. With ``views`` (view ->
    parameter), only the loads of views and the stores to their parameters."""
    if node.target is tracing_ops._if or not (graph_ids := subgraph_ids(node)):
        return [], [], []
    loops: list[int | None] = [None]
    if is_loop_node(node):
        loops = ctx.geometry.repeated_blocks(node, loop_block_ids(hf, node))
    if not loops:
        return [], [], []
    accesses: dict[object, list[_Access]] = {memory_ops.load: [], memory_ops.store: []}
    params = None if views is None else set(views.values())
    for graph_id in graph_ids:
        for access in _program_order(hf, graph_id):
            if (name := accessed_tensor(access)) is None:
                continue
            if views is not None and name not in (
                params if access.target is memory_ops.store else views
            ):
                continue
            parts = tuple(_loop_part(index, loops, ctx) for index in _indices(access))
            accesses[access.target].append(_Access(access, name, parts))
    return loops, accesses[memory_ops.load], accesses[memory_ops.store]


def _loop_dims(
    loops: list[int | None],
    reads: tuple[_LoopPart | None, ...],
    stores: tuple[_LoopPart | None, ...],
) -> list[LoopDims]:
    """For each of ``loops``, the dims of a load and of a store that it runs over in the
    same form. If each has a pair that is the same dim of the same elements, no
    iteration reads what an earlier one stored: the two differ in one of ``loops``,
    and there each has its own part, or the read is ahead of the store. A loop without
    one reads its part again after it was stored. (Only positions in a tile, ``t.index
    + k``, have a constant, and tiles only go up: Helion takes a step for grid
    positions alone.)"""
    return [
        frozenset(
            (read_dim, stored_dim)
            for read_dim, read in enumerate(reads)
            for stored_dim, stored in enumerate(stores)
            if read is not None
            and stored is not None
            and read[0] == loop
            and read[:2] == stored[:2]
            and read[2] >= stored[2]
        )
        for loop in loops
    ]


def _loop_part(
    index: object, block_ids: list[int | None], ctx: BuildContext
) -> _LoopPart | None:
    """The loop of ``block_ids`` whose tile or position ``index`` is, or is a tile in,
    the position's kind, and the constant added to it; ``None`` for any other index,
    also one that doesn't resolve, which refuses rather than reads stale."""
    if isinstance(index, slice):
        return None
    try:
        descriptor = resolve_index_descriptor(ctx, index)
    except UnsupportedOperationError:
        return None
    if descriptor.block_id is None:
        return None
    if descriptor.is_scalar:
        distinct = descriptor.is_offset or descriptor.kind == "tile_id"
        if descriptor.block_id not in block_ids or not distinct:
            return None
        return descriptor.block_id, descriptor.kind, descriptor.bias
    owner = ctx.geometry.owning_block(descriptor.block_id, block_ids)
    return None if owner is None else (owner, None, descriptor.bias)


def _indices(access: torch.fx.Node) -> list[object]:
    """The access's index per dim (``None`` adds an axis to the loaded value)."""
    return [index for index in access.args[1] if index is not None]


def equal_leading_dims(
    load: torch.fx.Node, tensor: torch.Tensor, ctx: BuildContext
) -> int:
    """The number of leading dims that the loaded tensor and ``tensor``, reshapes of
    one another, have in common."""
    count = 0
    for size, other in zip(load.args[0].meta["val"].shape, tensor.shape, strict=False):
        if ctx.sizes.expr(size) != ctx.sizes.expr(other):
            break
        count += 1
    return count


def _disjoint(load: torch.fx.Node, store: torch.fx.Node, ctx: BuildContext) -> bool:
    """Whether the load and the store, of reshapes of one tensor, share no element
    whatever their loops' positions are: their constant positions in the dims after
    some common leading ones are ranges of elements that don't overlap."""

    def span(access: torch.fx.Node, first: int) -> tuple[int, int] | None:
        """The elements accessed within the dims from ``first`` on."""
        sizes = [ctx.sizes.expr(size) for size in access.args[0].meta["val"].shape]
        if any(size.free_symbols for size in sizes[first:]):
            return None
        indices = _indices(access)
        begin, end = 0, 1
        stride = 1
        for dim in range(len(sizes) - 1, first - 1, -1):
            size = int(sizes[dim])
            index = indices[dim] if dim < len(indices) else slice(None)
            if isinstance(index, int) and -size <= index < size:
                low = high = index % size
            else:
                low, high = 0, size - 1
            begin += low * stride
            end += high * stride
            stride *= size
        return begin, end

    for first in range(equal_leading_dims(load, store.args[0].meta["val"], ctx) + 1):
        spans = span(load, first), span(store, first)
        if None in spans:
            continue
        (begin, end), (other_begin, other_end) = spans
        if end <= other_begin or other_end <= begin:
            return True
    return False


@dataclass(frozen=True)
class ScalarIndex:
    """A tensor access at a position given by runtime scalars."""

    tensor: str
    dim: int
    expr: object
    """The position, a ``sympy`` expression of the scalars' ``expr``."""
    size: int | None
    """The accessed dim's size, if static; a reshaped alias of another tensor has no
    argument of its own to read it from at the call."""


def runtime_index_expr(
    signature: KernelSignature, node: object, ctx: BuildContext | None = None
) -> object | None:
    """The expression of an index node computed from runtime integer scalars alone
    (their symbols, or a host-computed scalar like ``i = p + 1`` plus a constant), a
    position the host can check; else ``None``. A tile's position plus a scalar is
    refused: no check is written for its range."""
    if not isinstance(node, torch.fx.Node):
        return None
    value = node.meta.get("val")
    if not isinstance(value, torch.SymInt):
        return None
    expr = value.node.expr
    symbols = expr.free_symbols
    if not symbols:
        return None
    known = {s.expr for s in signature.scalars.values() if s.expr is not None}
    if expr in known or symbols <= known or any((expr - k).is_number for k in known):
        return expr
    if known and any(k.free_symbols & symbols for k in known):
        raise UnsupportedOperationError(
            "a tensor index adding a tile position and a runtime scalar",
            reason=f"the position {expr} isn't checked against the tensor's bounds",
            alternatives=["a runtime scalar alone, or a tile position alone"],
        )
    return None


def scalar_indices(
    hf: HostFunction, signature: KernelSignature
) -> tuple[ScalarIndex, ...]:
    """Every access at a runtime position, masked or guarded too: a call checks them
    whether or not they would run."""
    found: list[ScalarIndex] = []

    def visit(graph_id: int) -> None:
        for node in hf.device_ir.graphs[graph_id].graph.nodes:
            name = accessed_tensor(node)
            if name is not None:
                indices = (index for index in node.args[1] if index is not None)
                for dim, index in enumerate(indices):
                    if (expr := runtime_index_expr(signature, index)) is not None:
                        access = ScalarIndex(name, dim, expr, _static_size(node, dim))
                        found.append(access)
                        _check_alias_size(signature, access)
            for subgraph_id in subgraph_ids(node):
                visit(subgraph_id)

    for root_id in hf.device_ir.root_ids:
        visit(root_id)
    return tuple(dict.fromkeys(found))


def _static_size(node: torch.fx.Node, dim: int) -> int | None:
    """Dim ``dim`` of the tensor a load or store ``node`` accesses, if static."""
    value = (
        node.args[0].meta.get("val")
        if isinstance(node.args[0], torch.fx.Node)
        else None
    )
    if value is None or dim >= value.dim():
        return None
    size = value.shape[dim]
    if isinstance(size, torch.SymInt):
        return None if size.node.expr.free_symbols else int(size.node.expr)
    return int(size)


def _check_alias_size(signature: KernelSignature, access: ScalarIndex) -> None:
    """Refuse a runtime position into a tensor the call can't size: a reshaped alias
    of another tensor, of a runtime shape, has no argument, and a position out of
    bounds would store outside it."""
    if access.size is None and access.tensor not in signature.refs:
        raise UnsupportedOperationError(
            "a runtime position into a reshaped view of a runtime shape",
            reason=(
                f"'{access.tensor}' shares its elements with another argument and "
                "the call has no size to check the position against"
            ),
            alternatives=["static shapes", "a position on the tensor itself"],
        )


def _program_order(hf: HostFunction, graph_id: int) -> Iterator[torch.fx.Node]:
    """The graph's nodes, with each subgraph's nodes at its loop, if or while node."""
    for node in hf.device_ir.graphs[graph_id].graph.nodes:
        yield node
        for subgraph_id in subgraph_ids(node):
            yield from _program_order(hf, subgraph_id)


def _stored(nodes: list[torch.fx.Node]) -> set[str]:
    return {
        name
        for node in nodes
        if node.op == "call_function"
        and node.target is memory_ops.store
        and (name := accessed_tensor(node)) is not None
    }


def _runtime_scalar(hf: HostFunction, node: torch.fx.Node) -> ScalarArg | None:
    if node.op != "call_function" or node.target is not tracing_ops._get_symnode:
        return None
    key = node.args[0]
    value = node.meta.get("val")
    if (
        not isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool))
        or not value.node.expr.free_symbols
        or block_id_from_key(key) is not None
        or symbol_origin_info(hf, value) is not None
        or _on_tile_positions(hf, value.node.expr)
    ):
        return None
    symbol_origin = hf.expr_to_origin.get(value.node.expr)
    if symbol_origin is None or not symbol_origin.origin.is_host():
        return None
    if isinstance(value, torch.SymFloat):
        return ScalarArg(key, symbol_origin.origin.host_str(), torch.float64)
    if isinstance(value, torch.SymBool):
        return ScalarArg(key, symbol_origin.origin.host_str(), torch.bool)
    return ScalarArg(key, symbol_origin.origin.host_str(), torch.int64, value.node.expr)


def size_at_launch(
    hf: HostFunction, size: sympy.Symbol, resolve: Callable[[object], sympy.Expr]
) -> ScalarArg | None:
    """The size symbol ``size`` as a runtime scalar, for a function that has no argument
    with it; ``resolve`` gives a size as the expression to compare. Its key is that of no
    device value, and it has no ``expr``: no position is computed from it."""
    from helion._compiler.variable_origin import TensorSizeOrigin

    sources = []
    for name, value in hf.params.arguments.items():
        if isinstance(value, torch.Tensor):
            sources += [
                (f"{name}.size({dim})", True)
                for dim, other in enumerate(value.shape)
                if resolve(other) == size
            ]
        elif isinstance(value, torch.SymInt) and resolve(value) == size:
            sources.append((name, False))
    known = hf.expr_to_origin.get(size)
    if known is not None and known.origin.is_host():
        is_size = isinstance(known.origin, TensorSizeOrigin)
        sources.append((known.origin.host_str(), is_size))
    names = names_at_launch(hf)
    for host_expr, is_size in sources:
        nodes = ast.walk(ast.parse(host_expr, mode="eval"))
        if names >= {node.id for node in nodes if isinstance(node, ast.Name)}:
            key = f"size {host_expr}"
            return ScalarArg(key, host_expr, torch.int64, is_size=is_size)
    return None


def _on_tile_positions(hf: HostFunction, expr: sympy.Basic) -> bool:
    """Whether ``expr`` depends on a loop's position. Such a value exists on the device
    alone, though Helion names it by a host local when host code follows its loop."""
    return any(
        info[1] in SCALAR_SYMBOL_KINDS
        for symbol in expr.free_symbols
        if (info := symbol_origin_info(hf, symbol)) is not None
    )


def _declared_base(
    hf: HostFunction, tensor: torch.Tensor, tensor_params: list[str]
) -> str | None:
    """The declared parameter a host tensor is a view of, via origins and ``._base``;
    below autograd (in a dispatcher op's kernel) views have no ``_base``: there, the
    one parameter with its storage."""
    seen: set[int] = set()
    current: torch.Tensor | None = tensor
    while isinstance(current, torch.Tensor) and id(current) not in seen:
        seen.add(id(current))
        origin = hf.tensor_to_origin.get(current)
        if origin is not None and origin.host_str() in tensor_params:
            return origin.host_str()
        current = getattr(current, "_base", None)
    storage = tensor.untyped_storage()._cdata
    owners = [
        name
        for name in tensor_params
        if hf.params.arguments[name].untyped_storage()._cdata == storage
    ]
    return owners[0] if len(owners) == 1 else None


def _same_elements(view: torch.Tensor, base: torch.Tensor) -> bool:
    """Whether ``view`` provably holds all of ``base``'s elements in row-major order,
    and as the same values: no view of another dtype, of negated or of conjugated
    elements. Offsets are compared: a runtime-size parameter's is a symbol, not 0."""
    return (
        view.dtype == base.dtype
        and view.is_neg() == base.is_neg()
        and view.is_conj() == base.is_conj()
        and statically_known_true(view.storage_offset() == base.storage_offset())
        and statically_known_true(view.numel() == base.numel())
        and _row_major(view)
        and _row_major(base)
    )


def _row_major(tensor: torch.Tensor) -> bool:
    expected: int | torch.SymInt = 1
    for size, stride in reversed(list(zip(tensor.shape, tensor.stride(), strict=True))):
        if not statically_known_true(size == 1) and not statically_known_true(
            stride == expected
        ):
            return False
        expected = expected * size
    return True
