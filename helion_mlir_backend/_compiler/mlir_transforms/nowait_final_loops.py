"""``nowait_final_loops``: a worksharing loop that ends its parallel region skips
its own barrier.

``convert-scf-to-openmp`` turns a parallel loop into an ``omp.parallel`` whose
region is an ``omp.wsloop`` and its terminator. The loop's implicit barrier is then
followed at once by the region's join barrier, which waits for the same threads:
every parallel launch pays two barriers where one does. With ``nowait`` the loop's
barrier is dropped (a C ``parallel for`` construct has only the join barrier, too).
"""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import openmp as omp
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import has_clauses
from .utils import payload_ops


def _final_loop(parallel: ir.Operation) -> ir.Operation | None:
    """The ``omp.wsloop`` that ends ``parallel``'s region, if the region has no
    clause, its block's last ops are that loop and the terminator, and the loop
    has no clause but a static schedule (no ``nowait`` yet)."""
    if has_clauses(parallel):
        return None
    blocks = list(parallel.regions[0].blocks)
    if len(blocks) != 1:
        return None
    ops = [op.operation for op in blocks[0].operations]
    if len(ops) < 2 or ops[-1].name != "omp.terminator" or ops[-2].name != "omp.wsloop":
        return None
    loop = ops[-2]
    if has_clauses(loop, besides=["schedule_kind"]):
        return None
    if "schedule_kind" in loop.attributes and loop.attributes["schedule_kind"] != (
        ir.Attribute.parse("#omp.schedulekind<static>")
    ):
        return None
    return loop


@transform_op(modifies_payload=True)
class NowaitFinalLoopsOp(HelionTransformDialect.Operation, name="nowait_final_loops"):
    """Mark ``nowait`` each clause-free ``omp.wsloop`` (static or default
    schedule) that is the last op before the terminator of a clause-free
    ``omp.parallel``: the region's join barrier follows it. Other loops (one
    followed by more work, loops or regions with clauses) are left."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "NowaitFinalLoopsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for parallel in payload_ops(state, op.target, omp.ParallelOp):
            loop = _final_loop(parallel.operation)
            if loop is not None:
                loop.attributes["nowait"] = ir.UnitAttr.get()
        return DiagnosedSilenceableFailure.Success


def nowait_final_loops(target: ir.Value) -> NowaitFinalLoopsOp:
    """snake_case wrapper to create a NowaitFinalLoopsOp."""
    return NowaitFinalLoopsOp(target=target)
