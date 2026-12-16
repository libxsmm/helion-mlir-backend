"""``mark_branch_homes`` / ``return_to_branch_homes``: ops that loop-invariant
code motion takes out of a conditional branch inside a loop go back into it.

LICM also hoists pure ops out of regions nested in a loop body, e.g. an
``scf.if`` branch for a partial tile: that branch's setup (an empty tensor and
the loop that fills it, index math, slices) then runs on every iteration of the
hot path, and CSE may merge it with other branches' copies.

``mark_branch_homes`` (before LICM) gives every ``scf.if`` nested in an
``scf.for`` an id and every op with results inside one of its regions (also
in loops there, and loops themselves: LICM hoists invariant loops too) the
innermost such region as its home. ``return_to_branch_homes`` (after LICM,
before CSE) moves every marked op that is no longer in its home, and whose
results are used only inside it (or by other ops that go back there, or not
at all), to the start of its home's block, in program order; then it drops the
marks. An op inside a marked op that left its home (a hoisted loop) stays in
it unless its own home is inside it too. Ops that LICM took out of the loop body itself carry no mark and stay
hoisted; a marked op with a user outside its home stays where LICM put it."""

from mlir import ir
from mlir.dialects import ext
from mlir.dialects import transform
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op

_IF_ATTR = "helion.branch_if"
_HOME_ATTR = "helion.branch_home"


def _in_loop(op: ir.Operation) -> bool:
    parent = op.parent
    while parent is not None and parent.name != "func.func":
        if parent.name == "scf.for":
            return True
        parent = parent.parent
    return False


def _i64(value: int) -> ir.IntegerAttr:
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(64), value)


def _within(op: ir.Operation, block: ir.Block) -> ir.Operation | None:
    """The ancestor of ``op`` (or ``op``) directly in ``block``, if any."""
    while True:
        if op.block == block:
            return op
        parent = op.parent
        if parent is None or parent.name == "func.func":
            return None
        op = parent


def _encloses(outer: ir.Operation, op: ir.Operation) -> bool:
    """Whether ``op`` is ``outer`` or nested in one of its regions."""
    while True:
        if op == outer:
            return True
        parent = op.parent
        if parent is None or parent.name == "func.func":
            return False
        op = parent


def _op(owner: object) -> ir.Operation:
    return owner.operation if isinstance(owner, ir.OpView) else owner


def _targets(state: transform.TransformState, handle: ir.Value) -> list[ir.Operation]:
    return [t.operation for t in state.get_payload_ops(handle)]


@transform_op(modifies_payload=True)
class MarkBranchHomesOp(HelionTransformDialect.Operation, name="mark_branch_homes"):
    """Mark the ops of ``scf.if`` regions inside loops with their home (see
    the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "MarkBranchHomesOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        ifs: list[ir.Operation] = []

        def collect(visited: ir.Operation) -> ir.WalkResult:
            if visited.name == "scf.if" and _in_loop(visited):
                ifs.append(visited)
            return ir.WalkResult.ADVANCE

        for target in _targets(state, op.target):
            target.walk(collect, ir.WalkOrder.PRE_ORDER)
        # Pre-order: an inner scf.if comes later and overrides the home of
        # the ops in its regions.
        for number, branch in enumerate(ifs):
            branch.attributes[_IF_ATTR] = _i64(number)
            for index, region in enumerate(branch.regions):
                home = _i64(2 * number + index)

                def mark(
                    inner: ir.Operation, home: ir.IntegerAttr = home
                ) -> ir.WalkResult:
                    if len(inner.results):
                        inner.attributes[_HOME_ATTR] = home
                    return ir.WalkResult.ADVANCE

                for block in region.blocks:
                    for inner in block.operations:
                        inner.operation.walk(mark, ir.WalkOrder.PRE_ORDER)
        return DiagnosedSilenceableFailure.Success


@transform_op(modifies_payload=True)
class ReturnToBranchHomesOp(
    HelionTransformDialect.Operation, name="return_to_branch_homes"
):
    """Move marked ops that left their home back into it and drop the marks
    (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ReturnToBranchHomesOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        ifs: dict[int, ir.Operation] = {}
        marked: list[ir.Operation] = []

        def collect(visited: ir.Operation) -> ir.WalkResult:
            if _IF_ATTR in visited.attributes:
                ifs[ir.IntegerAttr(visited.attributes[_IF_ATTR]).value] = visited
            if _HOME_ATTR in visited.attributes:
                marked.append(visited)
            return ir.WalkResult.ADVANCE

        for target in _targets(state, op.target):
            target.walk(collect, ir.WalkOrder.PRE_ORDER)

        def home_block(moved: ir.Operation) -> ir.Block | None:
            home = ir.IntegerAttr(moved.attributes[_HOME_ATTR]).value
            branch = ifs.get(home // 2)
            if branch is None or home % 2 >= len(branch.regions):
                return None
            blocks = list(branch.regions[home % 2].blocks)
            return blocks[0] if len(blocks) == 1 else None

        # Decided last to first: an op goes back if all its users are in its
        # home or go back into it themselves (there, or into a branch nested
        # in it).
        going: dict[ir.Operation, ir.Block] = {}

        def lands_in(user: ir.Operation, block: ir.Block) -> bool:
            """Whether ``user`` is in ``block``, or will be once the ops
            already decided (it or an op around it) have gone back."""
            if _within(user, block) is not None:
                return True
            op: ir.Operation | None = user
            while op is not None and op.name != "func.func":
                if op in going:
                    target = going[op]
                    return target == block or (
                        _within(_op(target.owner), block) is not None
                    )
                op = _op(op.parent) if op.parent is not None else None
            return False

        def left_home(moved: ir.Operation) -> bool:
            block = home_block(moved)
            return block is not None and _within(moved, block) is None

        def rides_along(moved: ir.Operation, block: ir.Block) -> bool:
            """Whether ``moved`` is inside a marked op that left its home (a
            hoisted loop) while its own home ``block`` isn't: it stays inside
            that op, and goes back with it or not. A home inside the op takes
            it back within the op."""
            parent = moved.parent
            while parent is not None and parent.name != "func.func":
                if (
                    _HOME_ATTR in parent.attributes
                    and left_home(parent)
                    and not _encloses(parent, _op(block.owner))
                ):
                    return True
                parent = parent.parent
            return False

        for moved in reversed(marked):
            block = home_block(moved)
            if block is None or _within(moved, block) is not None:
                continue
            if rides_along(moved, block):
                continue
            users = [_op(use.owner) for result in moved.results for use in result.uses]
            if all(lands_in(user, block) for user in users):
                going[moved] = block
        fronts: dict[ir.Block, ir.Operation] = {}
        for moved in marked:
            if (block := going.get(moved)) is None:
                continue
            front = fronts.setdefault(block, next(iter(block.operations)).operation)
            moved.move_before(front)
        for moved in marked:
            del moved.attributes[_HOME_ATTR]
        for branch in ifs.values():
            del branch.attributes[_IF_ATTR]
        return DiagnosedSilenceableFailure.Success


def mark_branch_homes(target: ir.Value) -> MarkBranchHomesOp:
    """snake_case wrapper to create a MarkBranchHomesOp."""
    return MarkBranchHomesOp(target=target)


def return_to_branch_homes(target: ir.Value) -> ReturnToBranchHomesOp:
    """snake_case wrapper to create a ReturnToBranchHomesOp."""
    return ReturnToBranchHomesOp(target=target)
