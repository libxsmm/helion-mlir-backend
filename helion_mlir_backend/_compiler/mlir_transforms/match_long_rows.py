"""``match_long_rows``: copies, fills and elementwise ops too long to unroll.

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
such piece as their tile size. Longer ones that no such piece divides are left alone:
their last iteration would be masked.

Elementwise ops do keep values in registers for the next op, as far as these reach:
``linalg.generic`` and ``linalg.fill`` ops of static shape, written in the order of
their loops, are matched from ``_MAX_PIECES`` pieces on, twice the vector registers.
Their tile sizes leave at most ``_LOOP_PIECES`` pieces per iteration."""

import math

from lighthouse.dialects.transform.transform_ext.utils import tile_size_analysis as tsa
from lighthouse.dialects.transform.transform_ext.utils.tiling.common import (
    largest_divisor,
)
from lighthouse.dialects.transform.transform_ext.utils.tiling.common import (
    largest_multiple_divisor,
)
from lighthouse.execution.target import TargetInfo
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

# Pieces unrolled whole at most: a chain bufferization takes about 0.1 s for.
_MAX_PIECES = 64
# Pieces per iteration of the loops over longer ops.
_LOOP_PIECES = 16


def row_piece(op: ir.OpView) -> int | None:
    """The elements per loop iteration of the copy or fill ``op``, if it matches."""
    if len(op.results) != 1 or tsa.get_tile_sizes_attr(op) is not None:
        return None
    row = ir.RankedTensorType(op.results[0].type)
    if row.rank != 1 or not row.has_static_shape or row.shape[0] <= MAX_ROW_ELEMENTS:
        return None
    lanes = max(1, 8 * VECTOR_BYTES // bits(row.element_type))
    return largest_multiple_divisor(row.shape[0], MAX_ROW_ELEMENTS, lanes)


def elementwise_piece(op: ir.OpView, target: TargetInfo) -> list[int] | None:
    """The tile sizes of loops over the elementwise ``op``, if it matches: its
    innermost dims whole (0) as far as ``_LOOP_PIECES`` goes, then a part of one, the
    outer ones one piece at a time."""
    if len(op.results) != 1 or tsa.get_tile_sizes_attr(op) is not None:
        return None
    result = ir.RankedTensorType(op.results[0].type)
    output = ir.AffineMapAttr(list(linalg.get_indexing_maps(op))[-1]).value
    if not result.has_static_shape or output != ir.AffineMap.get_identity(result.rank):
        return None
    sizes = tsa.compute_tile_sizes(op, strategy="register_unroll", target=target)
    if sizes is None or any(
        size == 0 or dim % size for dim, size in zip(result.shape, sizes, strict=True)
    ):
        return None
    pieces = [dim // size for dim, size in zip(result.shape, sizes, strict=True)]
    if math.prod(pieces) <= _MAX_PIECES:
        return None
    loops = [0] * len(sizes)
    left = _LOOP_PIECES
    for dim in reversed(range(len(sizes))):
        taken = largest_divisor(pieces[dim], left)
        left //= taken
        if taken < pieces[dim]:
            loops[dim] = taken * sizes[dim]
            left = 1
    return loops


@transform_op(modifies_payload=False)
class MatchLongRowsOp(HelionTransformDialect.Operation, name="match_long_rows"):
    """The target's copies and fills of long rows and its long elementwise ops,
    annotated with the tile sizes of loops over them (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]
    rows: ext.Result[transform.AnyOpType[()]] = ext.infer_result()

    @staticmethod
    def run(
        op: "MatchLongRowsOp",
        _rewriter: transform.TransformRewriter,
        results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        target = TargetInfo.host()
        matched = []
        for long in payload_ops(
            state, op.target, (linalg.CopyOp, linalg.FillOp, linalg.GenericOp)
        ):
            sizes = None
            if not isinstance(long, linalg.GenericOp) and (piece := row_piece(long)):
                sizes = [piece]
            elif not isinstance(long, linalg.CopyOp):
                sizes = elementwise_piece(long, target)
            if sizes is not None:
                tsa.set_tile_sizes_attr(long, sizes)
                matched.append(long.operation)
        results.set_ops(op.rows, matched)
        return DiagnosedSilenceableFailure.Success


def match_long_rows(target: ir.Value) -> ir.Value:
    """snake_case wrapper to create a MatchLongRowsOp."""
    return MatchLongRowsOp(target=target).rows
