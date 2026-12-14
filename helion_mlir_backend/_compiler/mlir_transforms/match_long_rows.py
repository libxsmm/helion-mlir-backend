"""``match_long_rows``: copies and fills of rows too long to unroll.

The last register tiling stage unrolls every linalg op into vector-sized pieces,
each written into the result of the one before. Bufferization compares every read
of such a chain with every write and walks the chain for each pair, so its time
grows with the cube of the number of pieces: seconds for a few hundred. The rows
of a padded operand tile can be as long as a K chunk of a whole weight panel.

A copy or fill has no values to keep in registers between its pieces, so a loop
over longer pieces, which then unroll, does the same work.

Matched: ``linalg.copy`` and ``linalg.fill`` tensor ops without tile sizes, of one
static dim of more than ``MAX_ROW_ELEMENTS`` elements that pieces of at most
``MAX_ROW_ELEMENTS``, in whole vectors, divide. They are annotated with the largest
such piece as their tile size. Other ops are left alone, also longer ones that no
such piece divides: their last iteration would be masked."""

from lighthouse.dialects.transform.transform_ext.utils import tile_size_analysis as tsa
from lighthouse.dialects.transform.transform_ext.utils.tiling.common import (
    largest_multiple_divisor,
)
from mlir import ir
from mlir.dialects import ext
from mlir.dialects import linalg
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import MAX_ROW_ELEMENTS
from .utils import VECTOR_BYTES
from .utils import bits
from .utils import payload_ops


def row_piece(op: ir.OpView) -> int | None:
    """The elements per loop iteration of the copy or fill ``op``, if it matches."""
    if len(op.results) != 1 or tsa.get_tile_sizes_attr(op) is not None:
        return None
    row = ir.RankedTensorType(op.results[0].type)
    if row.rank != 1 or not row.has_static_shape or row.shape[0] <= MAX_ROW_ELEMENTS:
        return None
    lanes = max(1, 8 * VECTOR_BYTES // bits(row.element_type))
    return largest_multiple_divisor(row.shape[0], MAX_ROW_ELEMENTS, lanes)


@transform_op(modifies_payload=False)
class MatchLongRowsOp(HelionTransformDialect.Operation, name="match_long_rows"):
    """The target's copies and fills of long rows, annotated with the tile size of a
    loop over them (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]
    rows: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @staticmethod
    def run(
        op: "MatchLongRowsOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        matched = []
        for row in payload_ops(state, op.target, (linalg.CopyOp, linalg.FillOp)):
            piece = row_piece(row)
            if piece is not None:
                tsa.set_tile_sizes_attr(row, [piece])
                matched.append(row.operation)
        results.set_ops(op.rows, matched)
        return DiagnosedSilenceableFailure.Success


def match_long_rows(target: ir.Value) -> ir.Value:
    """snake_case wrapper to create a MatchLongRowsOp."""
    return MatchLongRowsOp(target=target).rows
