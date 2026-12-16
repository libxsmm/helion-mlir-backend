"""A tile loaded, then overwritten in its tensor, and used afterwards has its old
value: also when that use is only a store into another tensor, which bufferization
does after the overwriting one (``copy_overwritten_sources``)."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch

from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import copy_overwritten_sources

if TYPE_CHECKING:
    from collections.abc import Callable


def _swap(x: torch.Tensor, y: torch.Tensor) -> None:
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :]
        b = y[t, :]
        x[t, :] = b
        y[t, :] = a


def _swap_back(x: torch.Tensor, y: torch.Tensor) -> None:
    """The tensor stored first is the one read last."""
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :]
        b = y[t, :]
        y[t, :] = a
        x[t, :] = b


def _swap_points(x: torch.Tensor, y: torch.Tensor) -> None:
    for i in hl.grid(x.size(0)):
        a = x[i, :]
        b = y[i, :]
        x[i, :] = b
        y[i, :] = a


def _rotate(x: torch.Tensor, y: torch.Tensor) -> None:
    """A cycle of three: the halves of ``x`` and ``y``."""
    half = x.size(1) // 2
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :half]
        b = x[t, half:]
        c = y[t, :half]
        x[t, :half] = b
        x[t, half:] = c
        y[t, :half] = a


def _swap_rows(x: torch.Tensor, y: torch.Tensor) -> None:
    """Two tiles of one tensor; ``y`` gets a third that's overwritten too."""
    for t in hl.tile(x.size(1), block_size=8):
        a = x[0, t]
        b = x[1, t]
        x[0, t] = b
        x[1, t] = a
        y[0, t] = b
        y[1, t] = a


def _move_on(x: torch.Tensor, y: torch.Tensor) -> None:
    """Only a move: ``y`` gets the old ``x``, whose first store is computed."""
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :]
        x[t, :] = y[t, :] * 2.0
        y[t, :] = a


def _swap_views(x: torch.Tensor, y: torch.Tensor) -> None:
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :].reshape(t.block_size, 2, x.size(1) // 2)
        b = y[t, :].unsqueeze(0)
        x[t, :] = b.squeeze(0)
        y[t, :] = a.reshape(t.block_size, x.size(1))


def _accumulated(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> None:
    """The old tile is the accumulator of a product, done in its memory."""
    for t in hl.tile(x.size(0), block_size=16):
        total = x[t, :]
        total = total + y[t, :] @ w[:, :]
        x[t, :] = y[t, :]
        y[t, :] = total


def _three(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> None:
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :]
        b = y[t, :]
        c = z[t, :]
        x[t, :] = b
        y[t, :] = c
        z[t, :] = a


def _in_loop(x: torch.Tensor, y: torch.Tensor) -> None:
    for t in hl.tile(x.size(0), block_size=16):
        for u in hl.tile(x.size(1), block_size=4):
            a = x[t, u]
            b = y[t, u]
            x[t, u] = b
            y[t, u] = a


def _in_branch(x: torch.Tensor, y: torch.Tensor) -> None:
    for i in hl.grid(x.size(0)):
        if i % 3 == 0:
            a = x[i, :]
            b = y[i, :]
            x[i, :] = b
            y[i, :] = a


def _carried(x: torch.Tensor, y: torch.Tensor) -> None:
    """Columns move on by one: each is used in the next iteration."""
    for t in hl.tile(x.size(0), block_size=16):
        held = y[t, 0]
        for j in hl.grid(x.size(1)):
            current = x[t, j]
            x[t, j] = held
            held = current
        y[t, 0] = held


def _both(x: torch.Tensor, y: torch.Tensor) -> None:
    """The old value is used by a computation after the store."""
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :]
        x[t, :] = y[t, :] * 2.0
        y[t, :] = a * 3.0


def _halves(x: torch.Tensor, y: torch.Tensor) -> None:
    """Two regions of one tile."""
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :4]
        b = x[t, 4:]
        x[t, :4] = b
        x[t, 4:] = a
        y[t, :] = y[t, :] + 1.0


def _twice(x: torch.Tensor, y: torch.Tensor) -> None:
    """One computed value stored in both."""
    for t in hl.tile(x.size(0), block_size=16):
        value = x[t, :] * 2.0 + y[t, :]
        x[t, :] = value
        y[t, :] = value


def _unchanged(x: torch.Tensor, y: torch.Tensor) -> None:
    """The old tile stored in its own place, too."""
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, :]
        x[t, :] = a
        y[t, :] = a


def _shifted(x: torch.Tensor, y: torch.Tensor) -> None:
    """A tile stored next to where it was loaded, and elsewhere."""
    for t in hl.tile(x.size(0), block_size=16):
        a = x[t, 1:]
        x[t, :7] = a
        y[t, :7] = a


def _swap_ref(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return y, x


def _rotate_ref(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    half = x.size(1) // 2
    return (
        torch.cat([x[:, half:], y[:, :half]], 1),
        torch.cat([x[:, :half], y[:, half:]], 1),
    )


def _rows_ref(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    flipped = x[:2].flip(0)
    return torch.cat([flipped, x[2:]]), torch.cat([flipped, y[2:]])


def _branch_ref(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    swapped = (torch.arange(x.size(0)) % 3 == 0)[:, None]
    return torch.where(swapped, y, x), torch.where(swapped, x, y)


def _carried_ref(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.cat([y[:, :1], x[:, :-1]], 1), torch.cat([x[:, -1:], y[:, 1:]], 1)


_KERNELS: dict[str, tuple[Callable, Callable]] = {
    "swap": (_swap, _swap_ref),
    "swap_back": (_swap_back, _swap_ref),
    "swap_points": (_swap_points, _swap_ref),
    "rotate": (_rotate, _rotate_ref),
    "swap_rows": (_swap_rows, _rows_ref),
    "move_on": (_move_on, lambda x, y: (2 * y, x)),
    "swap_views": (_swap_views, _swap_ref),
    "in_loop": (_in_loop, _swap_ref),
    "in_branch": (_in_branch, _branch_ref),
    "carried": (_carried, _carried_ref),
    "twice": (_twice, lambda x, y: (2 * x + y, 2 * x + y)),
    "unchanged": (_unchanged, lambda x, y: (x, x)),
    "shifted": (
        _shifted,
        lambda x, y: (
            torch.cat([x[:, 1:], x[:, 7:]], 1),
            torch.cat([x[:, 1:], y[:, 7:]], 1),
        ),
    ),
    "both": (_both, lambda x, y: (2 * y, 3 * x)),
    "halves": (_halves, lambda x, y: (x.roll(4, 1), y + 1)),
}


def _check(name: str, rows: int) -> None:
    fn, reference = _KERNELS[name]
    x = torch.arange(rows * 8.0).reshape(rows, 8)
    y = -x - 1
    expected = [value.clone() for value in reference(x, y)]
    helion.kernel(fn, backend="mlir", config=helion.Config(block_sizes=[]))(x, y)
    torch.testing.assert_close([x, y], expected, rtol=0, atol=0)


# One tile (the grid loop folds away), and a partial last one.
@pytest.mark.parametrize("rows", [16, 35])
@pytest.mark.parametrize("name", _KERNELS)
def test_overwritten_tile_keeps_its_value(name: str, rows: int) -> None:
    _check(name, rows)


@pytest.mark.parametrize(
    ("name", "rows"), [("swap", 16), ("swap", 35), ("swap_views", 35), ("move_on", 16)]
)
def test_overwritten_tile_in_the_scalar_pipeline(
    name: str, rows: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_MLIR_PIPELINE", "scalar")
    _check(name, rows)


@pytest.mark.parametrize("rows", [16, 48, 35])
def test_overwritten_accumulator_keeps_its_value(rows: int) -> None:
    x = torch.arange(rows * 8.0).reshape(rows, 8)
    y, w = -x - 1, torch.arange(64.0).reshape(8, 8) % 5
    expected = [y.clone(), x + y @ w]
    kernel = helion.kernel(
        _accumulated, backend="mlir", config=helion.Config(block_sizes=[])
    )
    kernel(x, y, w)
    torch.testing.assert_close([x, y], expected, rtol=0, atol=0)


@pytest.mark.parametrize("rows", [16, 48, 35])
def test_three_tensors_rotate(rows: int) -> None:
    x = torch.arange(rows * 8.0).reshape(rows, 8)
    y, z = -x - 1, x + 1000
    expected = [y.clone(), z.clone(), x.clone()]
    kernel = helion.kernel(_three, backend="mlir", config=helion.Config(block_sizes=[]))
    kernel(x, y, z)
    torch.testing.assert_close([x, y, z], expected, rtol=0, atol=0)


def _apply(source: str) -> tuple[str, str]:
    """``source`` as printed, and after the transform op alone."""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            copy_overwritten_sources(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


def _forall(body: str, first: str, second: str) -> str:
    """Tiles ``first`` and ``second`` committed to ``%x`` and ``%y``; ``%a`` and
    ``%b`` are the old ones, ``%c`` is another."""
    return f"""
func.func @f(%x0: tensor<64xf32>, %y0: tensor<64xf32>, %c: tensor<16xf32>)
    -> (tensor<64xf32>, tensor<64xf32>) {{
  %r:2 = scf.forall (%i) = (0) to (64) step (16) shared_outs(%x = %x0, %y = %y0)
      -> (tensor<64xf32>, tensor<64xf32>) {{
    %a = tensor.extract_slice %x[%i] [16] [1] : tensor<64xf32> to tensor<16xf32>
    %b = tensor.extract_slice %y[%i] [16] [1] : tensor<64xf32> to tensor<16xf32>
    {body}
    scf.forall.in_parallel {{
      tensor.parallel_insert_slice {first} into %x[%i] [16] [1]
          : tensor<16xf32> into tensor<64xf32>
      tensor.parallel_insert_slice {second} into %y[%i] [16] [1]
          : tensor<16xf32> into tensor<64xf32>
    }}
  }}
  return %r#0, %r#1 : tensor<64xf32>, tensor<64xf32>
}}
"""


def _into(dest: str) -> str:
    """``%d``: a computation from ``%a`` and ``%c`` in the memory of ``dest``."""
    return f"""%e = tensor.empty() : tensor<16xf32>
    %d = linalg.map {{ arith.addf }} ins(%a, %c : tensor<16xf32>, tensor<16xf32>)
        outs({dest} : tensor<16xf32>)"""


@pytest.mark.parametrize(
    "source",
    [
        _forall("", "%b", "%a"),
        _forall(_into("%a"), "%c", "%d"),
        # The loop starts from another value and returns the old tile.
        _forall(
            """%c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c4 = arith.constant 4 : index
    %d = scf.for %j = %c0 to %c4 step %c1 iter_args(%v = %c) -> (tensor<16xf32>) {
      scf.yield %a : tensor<16xf32>
    }""",
            "%c",
            "%d",
        ),
    ],
    ids=["old_tile", "computed_in_it", "loop_result"],
)
def test_overwritten_source_is_copied(source: str) -> None:
    _, after = _apply(source)
    assert after.count("bufferization.alloc_tensor() copy") == 1


@pytest.mark.parametrize(
    "source",
    [
        # Of its own tensor, or committed before the old tile is overwritten.
        _forall("", "%a", "%b"),
        _forall("", "%a", "%a"),
        # In new memory or the second tensor's, computed before the commits.
        _forall(_into("%e"), "%c", "%d"),
        _forall(_into("%b"), "%c", "%d"),
        # The first commit's own value, in the overwritten memory.
        _forall(_into("%a"), "%d", "%d"),
    ],
    ids=["in_place", "stored_twice", "new_memory", "own_memory", "same_value"],
)
def test_other_sources_are_left_alone(source: str) -> None:
    before, after = _apply(source)
    assert after == before


def test_source_overwritten_by_the_second_commit_is_copied() -> None:
    _, after = _apply("""
func.func @f(%x0: tensor<64xf32>, %y0: tensor<64xf32>, %z0: tensor<64xf32>,
             %c: tensor<16xf32>)
    -> (tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) {
  %r:3 = scf.forall (%i) = (0) to (64) step (16)
      shared_outs(%x = %x0, %y = %y0, %z = %z0)
      -> (tensor<64xf32>, tensor<64xf32>, tensor<64xf32>) {
    %b = tensor.extract_slice %y[%i] [16] [1] : tensor<64xf32> to tensor<16xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %c into %x[%i] [16] [1]
          : tensor<16xf32> into tensor<64xf32>
      tensor.parallel_insert_slice %c into %y[%i] [16] [1]
          : tensor<16xf32> into tensor<64xf32>
      tensor.parallel_insert_slice %b into %z[%i] [16] [1]
          : tensor<16xf32> into tensor<64xf32>
    }
  }
  return %r#0, %r#1, %r#2 : tensor<64xf32>, tensor<64xf32>, tensor<64xf32>
}
""")
    assert after.count("bufferization.alloc_tensor() copy") == 1


_SHIFTED = {
    "forall": """
func.func @f(%x0: tensor<4x32xf32>, %y0: tensor<4x32xf32>)
    -> (tensor<4x32xf32>, tensor<4x32xf32>) {
  %r:2 = scf.forall (%i) in (4) shared_outs(%x = %x0, %y = %y0)
      -> (tensor<4x32xf32>, tensor<4x32xf32>) {
    %s = tensor.extract_slice %x[%i, 1] [1, 31] [1, 1]
        : tensor<4x32xf32> to tensor<1x31xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %s into %x[%i, 0] [1, 31] [1, 1]
          : tensor<1x31xf32> into tensor<4x32xf32>
      tensor.parallel_insert_slice %s into %y[%i, 0] [1, 31] [1, 1]
          : tensor<1x31xf32> into tensor<4x32xf32>
    }
  }
  return %r#0, %r#1 : tensor<4x32xf32>, tensor<4x32xf32>
}
""",
    "memref": """
func.func @f(%x: memref<32xf32>, %y: memref<32xf32>) {
  %t = bufferization.to_tensor %x restrict writable : memref<32xf32> to tensor<32xf32>
  %s = tensor.extract_slice %t[1] [31] [1] : tensor<32xf32> to tensor<31xf32>
  %d = memref.subview %x[0] [31] [1] : memref<32xf32> to memref<31xf32, strided<[1]>>
  %e = memref.subview %y[0] [31] [1] : memref<32xf32> to memref<31xf32, strided<[1]>>
  bufferization.materialize_in_destination %s in writable %d
      : (tensor<31xf32>, memref<31xf32, strided<[1]>>) -> ()
  bufferization.materialize_in_destination %s in writable %e
      : (tensor<31xf32>, memref<31xf32, strided<[1]>>) -> ()
  return
}
""",
}


@pytest.mark.parametrize("form", _SHIFTED)
def test_value_stored_at_another_place_of_its_memory_is_copied(form: str) -> None:
    """Both commits take the one copy: the first one's would overlap."""
    _, after = _apply(_SHIFTED[form])
    copy = re.search(r"(%\w+) = bufferization.alloc_tensor\(\) copy", after)
    assert copy is not None
    commits = re.findall(
        r"(?:parallel_insert_slice|materialize_in_destination) (%\w+)", after
    )
    assert commits[:2] == [copy[1]] * 2


def _one_commit(read: str, tile: str, view: str, write: str, stored: str) -> str:
    """A slice ``read`` of ``%x`` stored back into the slice ``write``, through
    ``view``."""
    return f"""
func.func @f(%x0: tensor<32x32xf32>, %n: index) -> tensor<32x32xf32> {{
  %r = scf.forall (%i) in (4) shared_outs(%x = %x0) -> tensor<32x32xf32> {{
    %s = tensor.extract_slice %x[%i, 0] {read} [1, 1]
        : tensor<32x32xf32> to {tile}
    {view}
    scf.forall.in_parallel {{
      tensor.parallel_insert_slice %v into %x[%i, 0] {write} [1, 1]
          : {stored} into tensor<32x32xf32>
    }}
  }}
  return %r : tensor<32x32xf32>
}}
"""


_CAST = "%v = tensor.cast %s : tensor<1x8xf32> to tensor<1x?xf32>"
_SAME = "%v = tensor.cast %s : tensor<?xf32> to tensor<?xf32>"
_RESHAPE = """%l = tensor.collapse_shape %s [[0, 1]]
        : tensor<4x8xf32> into tensor<32xf32>
    %v = tensor.expand_shape %l [[0, 1]] output_shape [8, 4]
        : tensor<32xf32> into tensor<8x4xf32>"""


@pytest.mark.parametrize(
    ("commit", "copies"),
    [
        # A full tile's size is a constant in its branch, a value in the commit.
        (("[1, 8]", "tensor<1x8xf32>", _CAST, "[1, %n]", "tensor<1x?xf32>"), 0),
        # As many elements from the same offset, but other ones.
        (("[4, 8]", "tensor<4x8xf32>", _RESHAPE, "[8, 4]", "tensor<8x4xf32>"), 1),
        (("[1, %n]", "tensor<?xf32>", _SAME, "[%n, 1]", "tensor<?xf32>"), 1),
    ],
    ids=["full_tile", "reshaped", "row_as_column"],
)
def test_value_stored_back_is_copied_unless_in_place(
    commit: tuple[str, str, str, str, str], copies: int
) -> None:
    _, after = _apply(_one_commit(*commit))
    assert after.count("bufferization.alloc_tensor() copy") == copies


def _entry(between: str) -> str:
    return f"""
func.func private @g(memref<16xf32>)
func.func @f(%m: memref<16xf32>, %n: memref<16xf32>) -> f32 {{
  %c0 = arith.constant 0 : index
  %x = bufferization.to_tensor %m restrict writable : memref<16xf32> to tensor<16xf32>
  %y = bufferization.to_tensor %n restrict writable : memref<16xf32> to tensor<16xf32>
  bufferization.materialize_in_destination %y in writable %m
      : (tensor<16xf32>, memref<16xf32>) -> ()
  {between}
  bufferization.materialize_in_destination %x in writable %n
      : (tensor<16xf32>, memref<16xf32>) -> ()
  %v = memref.load %m[%c0] : memref<16xf32>
  return %v : f32
}}
"""


def test_overwritten_argument_is_copied() -> None:
    _, after = _apply(_entry("%s = arith.constant 1 : index"))
    copy = after.index("bufferization.alloc_tensor() copy")
    assert copy < after.index("materialize_in_destination")


@pytest.mark.parametrize(
    "between",
    [
        "%s = memref.load %m[%c0] : memref<16xf32>",
        "func.call @g(%m) : (memref<16xf32>) -> ()",
        "%s = bufferization.to_tensor %m restrict : memref<16xf32> to tensor<16xf32>",
    ],
    ids=["load", "call", "to_tensor"],
)
def test_commits_do_not_move_past_memory_accesses(between: str) -> None:
    _, after = _apply(_entry(between))
    assert "alloc_tensor" not in after
    first = after.index("writable %arg0 : (")
    op = between.split("= ")[-1].split("(")[0].split(" %")[0].removeprefix("func.")
    assert first < after.index(op, first) < after.index("writable %arg1 : (")


@pytest.mark.parametrize(
    ("uses", "restrict", "on_tensor"),
    [
        ("", True, False),
        ("%d = memref.dim %m, %c0 : memref<16xf32>", True, False),
        (
            (
                "%t = bufferization.to_tensor %m restrict writable"
                " : memref<16xf32> to tensor<16xf32>"
            ),
            False,
            True,
        ),
        (
            "%v = memref.subview %m[0] [8] [1] : memref<16xf32> to memref<8xf32>",
            False,
            False,
        ),
    ],
    ids=["unused", "dim", "read", "viewed"],
)
def test_commit_is_restrict_only_if_nothing_else_uses_the_argument(
    uses: str, restrict: bool, on_tensor: bool
) -> None:
    _, after = _apply(f"""
func.func private @g() -> tensor<16xf32>
func.func @f(%m: memref<16xf32>) {{
  %c0 = arith.constant 0 : index
  {uses}
  %s = func.call @g() : () -> tensor<16xf32>
  bufferization.materialize_in_destination %s in writable %m
      : (tensor<16xf32>, memref<16xf32>) -> ()
  return
}}
""")
    assert (" in restrict writable %arg0" in after) == restrict
    assert (after.count("materialize_in_destination") == 2) == on_tensor
