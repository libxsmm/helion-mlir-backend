"""The loop hoisting schedule leaves the work of a conditional branch inside a
loop in that branch: loop-invariant code motion takes pure ops and invariant
loops out of regions nested in a loop body, and ``return_to_branch_homes``
moves them back (``mark_branch_homes`` notes where they were). What LICM takes
out of the loop body itself stays hoisted. Not covered here, as valid IR can't
express it before LICM: a marked op with a user outside its home (it stays
hoisted) and an ``scf.if`` region of several blocks (left alone). An op without
users goes back too, so its operands' producers do."""

from __future__ import annotations

from mlir import ir

from helion_mlir_backend._compiler import mlir_transforms as ht
from helion_mlir_backend._compiler.helion_transforms import hoist_loops

_SOURCE = """
func.func @f(%t: tensor<64x512xbf16>, %n: index, %c: i1) -> tensor<64x512xbf16> {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0.0 : bf16
  %r = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc = %t) -> (tensor<64x512xbf16>) {{
{body}
  }}
  return %r : tensor<64x512xbf16>
}}
"""


def _apply(body: str) -> str:
    source = _SOURCE.format(body=body)
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = hoist_loops()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        text = str(module)
    assert "helion.branch" not in text  # the marks are gone
    return text


def _in_branch(text: str, op: str) -> bool:
    """Whether every ``op`` comes after the first ``scf.if`` (inside it)."""
    return text.index(op) > text.index("scf.if")


def _hoisted(text: str, op: str) -> bool:
    """Whether the first ``op`` comes before the outermost ``scf.for``."""
    return text.index(op) < text.index("scf.for")


_BRANCH_ONLY = """
    %y = scf.if %c -> (tensor<64x512xbf16>) {
      scf.yield %acc : tensor<64x512xbf16>
    } else {
      %a = affine.apply affine_map<(d0)[s0] -> (d0 * 16 + s0)>(%n)[%n]
      %e = tensor.empty() : tensor<16x512xbf16>
      %s = tensor.insert_slice %e into %acc[%a, 0] [16, 512] [1, 1]
          : tensor<16x512xbf16> into tensor<64x512xbf16>
      scf.yield %s : tensor<64x512xbf16>
    }
    scf.yield %y : tensor<64x512xbf16>
"""


def test_ops_of_a_branch_stay_in_it() -> None:
    text = _apply(_BRANCH_ONLY)
    assert _in_branch(text, "tensor.empty")
    assert _in_branch(text, "affine.apply")


_BRANCH_LOOP = """
    %y = scf.if %c -> (tensor<64x512xbf16>) {
      scf.yield %acc : tensor<64x512xbf16>
    } else {
      %e = tensor.empty() : tensor<16x512xbf16>
      %f = scf.for %j = %c0 to %c16 step %c1 iter_args(%b = %e) -> (tensor<16x512xbf16>) {
        %row = tensor.extract_slice %b[%j, 0] [1, 512] [1, 1]
            : tensor<16x512xbf16> to tensor<1x512xbf16>
        %z = linalg.fill ins(%zero : bf16) outs(%row : tensor<1x512xbf16>) -> tensor<1x512xbf16>
        %w = tensor.insert_slice %z into %b[%j, 0] [1, 512] [1, 1]
            : tensor<1x512xbf16> into tensor<16x512xbf16>
        scf.yield %w : tensor<16x512xbf16>
      }
      %s = tensor.insert_slice %f into %acc[%n, 0] [16, 512] [1, 1]
          : tensor<16x512xbf16> into tensor<64x512xbf16>
      scf.yield %s : tensor<64x512xbf16>
    }
    scf.yield %y : tensor<64x512xbf16>
"""


def test_an_invariant_loop_of_a_branch_stays_in_it() -> None:
    """The loop goes back whole, its body with it."""
    text = _apply(_BRANCH_LOOP)
    assert _in_branch(text, "tensor.empty")
    assert _in_branch(text, "linalg.fill")
    assert text.count("scf.for") == 2


_LOOP_BODY = """
    %a = affine.apply affine_map<(d0)[s0] -> (d0 * 16 + s0)>(%n)[%n]
    %e = tensor.empty() : tensor<16x512xbf16>
    %y = scf.if %c -> (tensor<64x512xbf16>) {
      scf.yield %acc : tensor<64x512xbf16>
    } else {
      %s = tensor.insert_slice %e into %acc[%a, 0] [16, 512] [1, 1]
          : tensor<16x512xbf16> into tensor<64x512xbf16>
      scf.yield %s : tensor<64x512xbf16>
    }
    scf.yield %y : tensor<64x512xbf16>
"""


def test_ops_of_the_loop_body_stay_hoisted() -> None:
    """Even with their only user in a branch: they weren't in it."""
    text = _apply(_LOOP_BODY)
    assert _hoisted(text, "affine.apply")
    assert _hoisted(text, "tensor.empty")


_BOTH_BRANCHES = """
    %y = scf.if %c -> (tensor<64x512xbf16>) {
      %a = affine.apply affine_map<(d0)[s0] -> (d0 * 16 + s0)>(%n)[%n]
      %e = tensor.empty() : tensor<16x512xbf16>
      %s = tensor.insert_slice %e into %acc[%a, 0] [16, 512] [1, 1]
          : tensor<16x512xbf16> into tensor<64x512xbf16>
      scf.yield %s : tensor<64x512xbf16>
    } else {
      %b = affine.apply affine_map<(d0)[s0] -> (d0 * 16 + s0)>(%n)[%n]
      %x = tensor.extract_slice %acc[0, 0] [16, 512] [1, 1]
          : tensor<64x512xbf16> to tensor<16x512xbf16>
      %w = tensor.insert_slice %x into %acc[%b, 0] [16, 512] [1, 1]
          : tensor<16x512xbf16> into tensor<64x512xbf16>
      scf.yield %w : tensor<64x512xbf16>
    }
    scf.yield %y : tensor<64x512xbf16>
"""


def test_each_branch_keeps_its_own_ops() -> None:
    """Equal ops of two branches go back to each, before CSE could merge them
    above the loop, and stay apart after it."""
    text = _apply(_BOTH_BRANCHES)
    assert text.count("affine.apply") == 2
    assert _in_branch(text, "affine.apply")
    assert _in_branch(text, "tensor.empty")


_LOOP_INVARIANT_INSIDE = """
    %y = scf.if %c -> (tensor<64x512xbf16>) {
      scf.yield %acc : tensor<64x512xbf16>
    } else {
      %e = tensor.empty() : tensor<16x512xbf16>
      %f = scf.for %j = %c0 to %c16 step %c1 iter_args(%b = %e) -> (tensor<16x512xbf16>) {
        %k = affine.apply affine_map<()[s0] -> (s0 * 3)>()[%n]
        %row = tensor.extract_slice %b[%j, %k] [1, 16] [1, 1]
            : tensor<16x512xbf16> to tensor<1x16xbf16>
        %z = linalg.fill ins(%zero : bf16) outs(%row : tensor<1x16xbf16>) -> tensor<1x16xbf16>
        %w = tensor.insert_slice %z into %b[%j, %k] [1, 16] [1, 1]
            : tensor<1x16xbf16> into tensor<16x512xbf16>
        scf.yield %w : tensor<16x512xbf16>
      }
      %s = tensor.insert_slice %f into %acc[%n, 0] [16, 512] [1, 1]
          : tensor<16x512xbf16> into tensor<64x512xbf16>
      scf.yield %s : tensor<64x512xbf16>
    }
    scf.yield %y : tensor<64x512xbf16>
"""


def test_an_op_hoisted_out_of_a_loop_in_a_branch_stays_in_the_branch() -> None:
    """Invariant in the inner loop, it may leave that loop (as before LICM
    looked into branches), but not the branch."""
    text = _apply(_LOOP_INVARIANT_INSIDE)
    assert _in_branch(text, "affine.apply")
    assert text.index("scf.for", text.index("scf.if")) > text.index("tensor.empty")


_NESTED = """
    %y = scf.if %c -> (tensor<64x512xbf16>) {
      scf.yield %acc : tensor<64x512xbf16>
    } else {
      %a = affine.apply affine_map<(d0)[s0] -> (d0 * 16 + s0)>(%n)[%n]
      %d = arith.cmpi slt, %a, %c16 : index
      %z = scf.if %d -> (tensor<64x512xbf16>) {
        %e = tensor.empty() : tensor<16x512xbf16>
        %s = tensor.insert_slice %e into %acc[%a, 0] [16, 512] [1, 1]
            : tensor<16x512xbf16> into tensor<64x512xbf16>
        scf.yield %s : tensor<64x512xbf16>
      } else {
        scf.yield %acc : tensor<64x512xbf16>
      }
      scf.yield %z : tensor<64x512xbf16>
    }
    scf.yield %y : tensor<64x512xbf16>
"""


def test_ops_of_nested_branches_go_back_to_their_own() -> None:
    text = _apply(_NESTED)
    inner = text.index("scf.if", text.index("scf.if") + 1)
    assert text.index("affine.apply") > text.index("scf.if")
    assert text.index("affine.apply") < inner
    assert text.index("tensor.empty") > inner


_DEAD_USER = """
    %y = scf.if %c -> (tensor<64x512xbf16>) {
      scf.yield %acc : tensor<64x512xbf16>
    } else {
      %e = tensor.empty() : tensor<16x512xbf16>
      %f = linalg.fill ins(%zero : bf16) outs(%e : tensor<16x512xbf16>) -> tensor<16x512xbf16>
      %dead = tensor.extract_slice %f[0, 0] [1, 512] [1, 1]
          : tensor<16x512xbf16> to tensor<1x512xbf16>
      %s = tensor.insert_slice %f into %acc[%n, 0] [16, 512] [1, 1]
          : tensor<16x512xbf16> into tensor<64x512xbf16>
      scf.yield %s : tensor<64x512xbf16>
    }
    scf.yield %y : tensor<64x512xbf16>
"""


def test_an_op_without_users_keeps_its_producers_in_the_branch() -> None:
    """A hoisted op whose result nobody reads goes back as well: otherwise the
    ops it reads, used in the branch and by it, stay hoisted with it."""
    text = _apply(_DEAD_USER)
    assert _in_branch(text, "tensor.empty")
    assert _in_branch(text, "linalg.fill")


_DEAD_IN_A_LOOP = _BRANCH_LOOP.replace(
    "        %row = tensor.extract_slice",
    "        %dead = arith.addi %j, %c1 : index\n        %row = tensor.extract_slice",
)


def _return_only(body: str) -> str:
    """The IR right after mark, LICM and return (no cleanup), verified."""
    from lighthouse.schedule.builders import schedule_boilerplate
    import lighthouse.transform as lh_transform
    from mlir.dialects import transform

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_SOURCE.format(body=body))
        ht.HelionTransformDialect.load()
        with schedule_boilerplate() as (schedule, named_seq):
            funcs = lh_transform.match_op(named_seq.bodyTarget, "func.func")
            ht.mark_branch_homes(funcs)
            transform.apply_licm(lh_transform.match_op(named_seq.bodyTarget, "scf.for"))
            ht.return_to_branch_homes(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def test_an_op_without_users_in_a_hoisted_loop_stays_in_the_loop() -> None:
    """The dead op is decided before its loop: it goes back with the loop and
    doesn't leave it on its own. The IR right after return_to_branch_homes
    (no cleanup, which would drop the dead op) verifies."""
    assert "%dead" in _DEAD_IN_A_LOOP
    text = _return_only(_DEAD_IN_A_LOOP)
    inner = text.index("scf.for", text.index("scf.if"))
    assert text.index("arith.addi") > inner  # in the inner loop, in the branch


_HOME_IN_A_HOISTED_LOOP = """
    %y = scf.if %c -> (tensor<64x512xbf16>) {
      scf.yield %acc : tensor<64x512xbf16>
    } else {
      %e = tensor.empty() : tensor<16x512xbf16>
      %f = scf.for %j = %c0 to %c16 step %c1 iter_args(%b = %e) -> (tensor<16x512xbf16>) {
        %g = scf.for %k = %c0 to %c4 step %c1 iter_args(%bb = %b) -> (tensor<16x512xbf16>) {
          %y2 = scf.if %c -> (tensor<16x512xbf16>) {
            %z = affine.apply affine_map<(d0) -> (d0 * 3)>(%j)
            %row = tensor.extract_slice %bb[%j, %z] [1, 16] [1, 1]
                : tensor<16x512xbf16> to tensor<1x16xbf16>
            %w = linalg.fill ins(%zero : bf16) outs(%row : tensor<1x16xbf16>) -> tensor<1x16xbf16>
            %v = tensor.insert_slice %w into %bb[%j, %z] [1, 16] [1, 1]
                : tensor<1x16xbf16> into tensor<16x512xbf16>
            scf.yield %v : tensor<16x512xbf16>
          } else {
            scf.yield %bb : tensor<16x512xbf16>
          }
          scf.yield %y2 : tensor<16x512xbf16>
        }
        scf.yield %g : tensor<16x512xbf16>
      }
      %s = tensor.insert_slice %f into %acc[%n, 0] [16, 512] [1, 1]
          : tensor<16x512xbf16> into tensor<64x512xbf16>
      scf.yield %s : tensor<64x512xbf16>
    }
    scf.yield %y : tensor<64x512xbf16>
"""


def test_an_op_whose_home_is_inside_a_hoisted_loop_goes_back_there() -> None:
    """LICM takes ``%z`` (invariant in the innermost loop, not in its parent)
    out of the inner branch into the middle loop, and the middle loop out of
    the outer branch: both go back, ``%z`` into the inner branch within it."""
    text = _return_only(_HOME_IN_A_HOISTED_LOOP)
    inner_if = text.index("scf.if", text.index("scf.for", text.index("scf.if")))
    assert text.index("affine.apply") > inner_if
