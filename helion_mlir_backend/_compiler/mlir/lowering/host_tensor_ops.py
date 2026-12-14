"""Host tensors: function arguments, and reshapes of the parameters they alias."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import helion.language._tracing_ops as tracing_ops
from mlir.dialects import tensor as tensor_d
import mlir.ir as ir
import sympy

from ..analysis.signature import equal_leading_dims
from ..support import UnsupportedOperationError
from . import emit
from .registry import lowers
from .tensor_state import owner_of

if TYPE_CHECKING:
    import torch

    from ..build_context import BuildContext
    from .tensor_state import OwnedDim


@lowers(tracing_ops._host_tensor)
def lower_host_tensor(ctx: BuildContext, node: torch.fx.Node) -> ir.Value:
    """``_host_tensor(name)``: the function argument of ``name``, or the reshape of
    the parameter a host view aliases (``KernelSignature.aliases``)."""
    name = node.args[0]
    if name in ctx.param_to_value:
        return ctx.param_to_value[name]
    return _reshaped_alias(ctx, ctx.signature.aliases[name], node)


def _reshaped_alias(ctx: BuildContext, base: str, alias: torch.fx.Node) -> ir.Value:
    """Parameter ``base`` in the shape of its host reshape ``alias`` (collapsed to
    1-D, then expanded). Runtime sizes come from ``ctx.sizes``."""
    base_value = ctx.param_to_value[base]
    base_sizes = ctx.sizes.ref(base)
    alias_sizes = [ctx.sizes.expr(size) for size in alias.meta["val"].shape]
    if alias_sizes == base_sizes:
        return base_value
    base_numel = sympy.prod(base_sizes)
    if sympy.simplify(sympy.prod(alias_sizes) - base_numel) != 0:
        raise UnsupportedOperationError(
            f"host view '{alias.args[0]}'",
            reason=f"cannot show that {alias_sizes} has {base_numel} elements",
        )
    dynamic = ir.ShapedType.get_dynamic_size()
    element_type = ir.RankedTensorType(base_value.type).element_type
    base_rank = len(base_sizes)
    alias_shape = [dynamic if size.free_symbols else int(size) for size in alias_sizes]
    result_type = ir.RankedTensorType.get(alias_shape, element_type)
    if len(alias_shape) == 1:
        return tensor_d.CollapseShapeOp(
            result_type, base_value, [list(range(base_rank))]
        ).result
    flat_value = base_value
    if base_rank != 1:
        flat_dim = dynamic if base_numel.free_symbols else int(base_numel)
        flat_value = tensor_d.CollapseShapeOp(
            ir.RankedTensorType.get([flat_dim], element_type),
            base_value,
            [list(range(base_rank))],
        ).result
    output = [ctx.sizes.value(size) for size in alias_sizes]
    return tensor_d.ExpandShapeOp(
        result_type,
        flat_value,
        [list(range(len(alias_shape)))],
        [size for size in output if isinstance(size, ir.Value)],
        alias_shape,
    ).result


def current_view(
    ctx: BuildContext, load: torch.fx.Node
) -> tuple[ir.Value, dict[int, OwnedDim]]:
    """The host view ``load`` reads, of the value its parameter has at the load, and
    the dims of which it is only the iteration's region: the parameter's value with
    the dims after those it has in common with the view reshaped. Refused where the
    region isn't one of the view: never the values from before a store."""
    view, shape = load.args[0].args[0], load.args[0].meta["val"].shape
    param = ctx.signature.aliases[view]
    value, owned = ctx.tensors.value(param), ctx.tensors.owned(param)
    count = equal_leading_dims(load, ctx.signature.refs[param].fake, ctx)
    sizes = [ctx.sizes.expr(size) for size in shape[count:]]
    if count == len(shape) == ir.RankedTensorType(value.type).rank:
        reshaped = value
    else:
        reshaped = _reshaped_rest(value, count, sizes)
    if (
        reshaped is None
        or param in ctx.programs_shared
        or not _in_region(ctx, load, owned, count)
    ):
        raise UnsupportedOperationError(
            f"a read of '{view}', a view of '{param}', after a store to '{param}'",
            reason="without a barrier between them, the read can't see the store",
            alternatives=[
                f"reading '{param}' itself",
                "hl.barrier() between the store's loop and the read's",
            ],
        )
    return reshaped, owned


def _in_region(
    ctx: BuildContext, load: torch.fx.Node, owned: dict[int, OwnedDim], count: int
) -> bool:
    """Whether ``load`` indexes the ``owned`` dims as the parameter's accesses do, and
    they are among the first ``count``, which the view has in common with it."""
    indices = [index for index in load.args[1] if index is not None]
    return all(
        dim < min(count, len(indices))
        and owner_of(ctx, indices[dim], [owner.block_id]) == owner
        for dim, owner in owned.items()
    )


def _reshaped_rest(
    value: ir.Value, count: int, sizes: list[sympy.Expr]
) -> ir.Value | None:
    """``value`` with the dims from ``count`` on in ``sizes``; ``None`` if these, or
    the ones they replace, aren't static or are none."""
    value_type = ir.RankedTensorType(value.type)
    leading, rest = value_type.shape[:count], value_type.shape[count:]
    if not rest or not sizes or any(map(ir.ShapedType.is_dynamic_size, rest)):
        return None
    if any(size.free_symbols for size in sizes):
        return None
    shape = [*leading, *map(int, sizes)]
    if math.prod(rest) != math.prod(shape[count:]):
        return None
    element_type = value_type.element_type
    groups = [[dim] for dim in range(count)]
    if len(rest) > 1:
        value = tensor_d.CollapseShapeOp(
            ir.RankedTensorType.get([*leading, math.prod(rest)], element_type),
            value,
            [*groups, list(range(count, len(value_type.shape)))],
        ).result
    if len(sizes) == 1:
        return value
    return tensor_d.ExpandShapeOp(
        ir.RankedTensorType.get(shape, element_type),
        value,
        [*groups, list(range(count, len(shape)))],
        [size for size in emit.sizes(value)[:count] if isinstance(size, ir.Value)],
        shape,
    ).result
