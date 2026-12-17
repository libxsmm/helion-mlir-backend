"""``grid_schedule``: the OpenMP schedule a kernel's config asks for, on the
worksharing loops of its grid.

``convert-scf-to-openmp`` emits ``omp.wsloop`` without a schedule: each thread
runs one contiguous block of the grid. A grid whose cells' work comes from the
data (ranges read from a tensor) can then leave most threads idle while a few
run all the work. A kernel whose author knows this may ask, through its config,
for the module attribute :data:`GRID_SCHEDULE_ATTR`; its value ``dynamic`` gives
each top-level loop ``schedule(dynamic, nonmonotonic)``: each thread starts on
its own block of the grid, and threads that run out of work take iterations
from the others' blocks. Grid iterations have no order, so any schedule
computes the same results. Without the attribute nothing changes.
"""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import openmp as omp
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import payload_ops

GRID_SCHEDULE_ATTR = "helion.grid_schedule"
"""The module attribute naming the grid's schedule (a string)."""
GRID_SCHEDULES = ("static", "dynamic")
"""The schedules a kernel may ask for; ``static`` (the default) is the
contiguous blocks, and is not recorded."""


def _module_of(op: ir.Operation) -> ir.Operation:
    while op.parent is not None:
        op = op.parent.operation
    return op


def _requested(op: ir.Operation) -> str | None:
    attributes = _module_of(op).attributes
    if GRID_SCHEDULE_ATTR not in attributes:
        return None
    return ir.StringAttr(attributes[GRID_SCHEDULE_ATTR]).value


def _top_level(wsloop: ir.Operation) -> bool:
    parent = wsloop.parent
    while parent is not None:
        if parent.operation.name == "omp.wsloop":
            return False
        parent = parent.operation.parent
    return True


@transform_op(modifies_payload=True)
class GridScheduleOp(HelionTransformDialect.Operation, name="grid_schedule"):
    """Give each top-level ``omp.wsloop`` without a schedule the one the
    module's :data:`GRID_SCHEDULE_ATTR` names; nothing without it. An unknown
    value fails the transform."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "GridScheduleOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        loops = payload_ops(state, op.target, omp.WsloopOp)
        if not loops:
            return DiagnosedSilenceableFailure.Success
        kind = _requested(loops[0].operation)
        if kind is None or kind == "static":
            return DiagnosedSilenceableFailure.Success
        if kind not in GRID_SCHEDULES:
            _module_of(loops[0].operation).location.emit_error(
                f"grid_schedule: unknown grid schedule {kind!r}; "
                f"expected one of {GRID_SCHEDULES}"
            )
            return DiagnosedSilenceableFailure.DefiniteFailure
        kind_attr = ir.Attribute.parse(f"#omp.schedulekind<{kind}>")
        # OpenMP's default for dynamic, spelled out.
        mod_attr = ir.Attribute.parse("#omp.sched_mod<nonmonotonic>")
        for wsloop in loops:
            loop = wsloop.operation
            if _top_level(loop) and "schedule_kind" not in loop.attributes:
                loop.attributes["schedule_kind"] = kind_attr
                loop.attributes["schedule_mod"] = mod_attr
        return DiagnosedSilenceableFailure.Success


def grid_schedule(target: ir.Value) -> GridScheduleOp:
    """snake_case wrapper to create a GridScheduleOp."""
    return GridScheduleOp(target=target)
