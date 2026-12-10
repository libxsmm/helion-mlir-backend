"""``widen_amx_register_tiles``: AMX register tiles of one block of rows span 64
columns.

Lighthouse's parallel register tile of a bf16 AMX contraction is 32 x 32: 2 x 2
accumulator blocks of 16 x 16. With at most 16 rows the rows are one block, and
the tile is 16 x 32. Each register tile runs its whole K loop, so a VNNI operand
packed in panels wider than 32 columns (``[N/P, K/2, P, 2]``, P = 64) is read in
two strided passes over K, each taking half of every K pair's row. A 16 x 64
tile holds the same four accumulator blocks (with one A and one B tile, 6 of the
8 tile registers) and reads each K pair's 64 columns in one pass.

Run before lighthouse's ``register_parallel`` tiling: it keeps existing tile
size annotations (``assign_tile_sizes``), as for ``pin_amx_off_tile_sizes``.

Matched: linalg contractions with one result, on AMX (``is_amx_bf16_contraction``
for the host, not ``AMX_OFF_ATTR_NAME``), in VNNI layout, without tile sizes, whose
``register_parallel`` tile sizes take the columns (the innermost parallel dim) in
32 and whose result has a static rows dim (the next parallel dim) of at most 16
and a static columns dim of a multiple of 64. They get those tile sizes with 64
columns. Other ops are left alone."""

from lighthouse.dialects.transform.transform_ext.utils import tile_size_analysis as tsa
from lighthouse.dialects.transform.transform_ext.utils.tiling.common import (
    output_tensor_dim_of_iter_dim,
)
from lighthouse.dialects.transform.transform_ext.utils.tiling.common import (
    parallel_and_reduction_dims,
)
from lighthouse.dialects.transform.transform_ext.utils.tiling.target_caps import (
    is_amx_bf16_contraction,
)
from lighthouse.execution.target import TargetInfo
from lighthouse.utils.mlir import indexing_maps
from lighthouse.utils.mlir import linalg_outputs
from lighthouse.utils.mlir import vnni_reduction_dims
from mlir import ir
from mlir.dialects import ext
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .pin_amx_off_tile_sizes import AMX_OFF_ATTR_NAME
from .utils import is_linalg
from .utils import payload_ops

# Rows of one AMX accumulator block.
_BLOCK_ROWS = 16
# Columns of lighthouse's register tile, and of the wide one: four 16-column blocks.
_COLUMNS = 32
_WIDE_COLUMNS = 64


def wide_tile_sizes(op: ir.OpView, target: TargetInfo) -> list[int] | None:
    """``op``'s ``register_parallel`` tile sizes with 64 columns, if it matches
    (see the module docstring); else ``None``."""
    if len(op.results) != 1 or AMX_OFF_ATTR_NAME in op.operation.attributes:
        return None
    if not is_amx_bf16_contraction(op, target) or vnni_reduction_dims(op) is None:
        return None
    if tsa.get_tile_sizes_attr(op) is not None:
        return None
    sizes = tsa.compute_tile_sizes(op, strategy="register_parallel", target=target)
    out_map = indexing_maps(op)[-1]
    parallel, _ = parallel_and_reduction_dims(out_map)
    if sizes is None or len(parallel) < 2:
        return None
    rows, columns = parallel[-2], parallel[-1]
    to_result = output_tensor_dim_of_iter_dim(out_map)
    shape = ir.ShapedType(linalg_outputs(op)[0].type).shape
    rows_size, columns_size = shape[to_result[rows]], shape[to_result[columns]]
    if (
        sizes[columns] != _COLUMNS
        or not ir.ShapedType.is_static_size(rows_size)
        or not ir.ShapedType.is_static_size(columns_size)
        or rows_size > _BLOCK_ROWS
        or columns_size % _WIDE_COLUMNS
    ):
        return None
    sizes = list(sizes)
    sizes[columns] = _WIDE_COLUMNS
    return sizes


@transform_op(modifies_payload=True)
class WidenAmxRegisterTilesOp(
    HelionTransformDialect.Operation, name="widen_amx_register_tiles"
):
    """Annotate the target's matching AMX contractions with 16 x 64 register
    tiles (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "WidenAmxRegisterTilesOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        target = TargetInfo.host()
        for candidate in payload_ops(state, op.target, ir.OpView):
            if not is_linalg(candidate):
                continue
            sizes = wide_tile_sizes(candidate, target)
            if sizes is not None:
                tsa.set_tile_sizes_attr(candidate, sizes)
        return DiagnosedSilenceableFailure.Success


def widen_amx_register_tiles(target: ir.Value) -> WidenAmxRegisterTilesOp:
    """snake_case wrapper to create a WidenAmxRegisterTilesOp."""
    return WidenAmxRegisterTilesOp(target=target)
