"""``merge_parallel_regions``: consecutive parallel loops run in one parallel region.

``convert-scf-to-openmp`` gives every parallel loop (a top-level grid, one per
``hl.barrier()`` phase) an ``omp.parallel`` of its own: between two phases the threads
join and start again. In one region, each loop's implicit barrier is what separates it
from the next. LLVM's OpenMPOpt can merge regions too (off by default), but only after
the translation, where the runtime-call form hides the loops: here the rule can be
limited to functions with a runtime size (``has_runtime_size``), and the serial copy of
a group (``serial_single_iterations``) and its last barrier (``nowait_final_loops``)
follow from the merged region.

That serial copy covers a whole run of loops. Where one of them has a single iteration
and another has more, the single one is one thread's share of the region and costs a
barrier; in a region of its own it would run on the calling thread alone.
"""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import func
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .utils import has_clauses
from .utils import has_runtime_size
from .utils import payload_ops

# Ops between two regions that read no memory, so that no region's writes reach
# them: values computed from sizes and other such values.
_PURE = (
    "affine.apply",
    "affine.max",
    "affine.min",
    "llvm.mlir.constant",
    "memref.dim",
    "memref.get_global",
    "ub.poison",
)


def _plain_loop(op: ir.Operation) -> ir.Operation | None:
    """The ``omp.wsloop`` of a clause-free ``omp.parallel`` that holds one
    clause-free loop and the terminator."""
    if op.name != "omp.parallel" or has_clauses(op):
        return None
    blocks = list(op.regions[0].blocks)
    if len(blocks) != 1 or len(blocks[0].arguments):
        return None
    ops = [inner.operation for inner in blocks[0].operations]
    if [inner.name for inner in ops] != ["omp.wsloop", "omp.terminator"]:
        return None
    return None if has_clauses(ops[0]) else ops[0]


def _movable(op: ir.Operation) -> bool:
    return not len(list(op.regions)) and (
        op.name in _PURE or op.name.startswith("arith.")
    )


@transform_op(modifies_payload=True)
class MergeParallelRegionsOp(
    HelionTransformDialect.Operation, name="merge_parallel_regions"
):
    """Merge runs of clause-free ``omp.parallel`` ops of one clause-free
    ``omp.wsloop`` each in a block into the first, each loop ending in its implicit
    barrier: in functions with a runtime size, where only ops that read no memory
    lie between them (those move before the first). Regions past any other op are
    left."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "MergeParallelRegionsOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        seen = []
        for function in payload_ops(state, op.target, func.FuncOp):
            if not has_runtime_size(function.operation):
                continue
            for parallel in _parallel_ops(function.operation):
                if not any(parallel.block == other for other in seen):
                    seen.append(parallel.block)
        for block in seen:
            for regions, between in _runs(block):
                _merge(regions, between)
        return DiagnosedSilenceableFailure.Success


def _parallel_ops(function: ir.Operation) -> list[ir.Operation]:
    found: list[ir.Operation] = []

    def collect(visited: ir.Operation) -> ir.WalkResult:
        if visited.name == "omp.parallel":
            found.append(visited)
        return ir.WalkResult.ADVANCE

    function.walk(collect, ir.WalkOrder.PRE_ORDER)
    return found


def _runs(block: ir.Block) -> list[tuple[list, list]]:
    """The mergeable runs of ``block``: their regions and the ops between them."""
    runs, regions, between, pending = [], [], [], []
    for op in [op.operation for op in block.operations]:
        if _plain_loop(op) is not None:
            regions.append(op)
            between += pending
            pending = []
        elif regions and _movable(op):
            pending.append(op)
        else:
            runs.append((regions, between))
            regions, between, pending = [], [], []
    runs.append((regions, between))
    return [(regions, between) for regions, between in runs if len(regions) > 1]


def _merge(regions: list[ir.Operation], between: list[ir.Operation]) -> None:
    first, *others = regions
    for op in between:
        op.move_before(first)
    terminator = first.regions[0].blocks[0].operations[-1].operation
    for region in others:
        _plain_loop(region).move_before(terminator)
        region.erase()


def merge_parallel_regions(target: ir.Value) -> MergeParallelRegionsOp:
    """snake_case wrapper to create a MergeParallelRegionsOp."""
    return MergeParallelRegionsOp(target=target)
