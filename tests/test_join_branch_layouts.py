"""Buffers that come out of branches keep the strides these agree in
(``join_branch_layouts``): else the tiles of a row whose last one is partial are read and
copied element by element."""

from __future__ import annotations

import re

import helion
import helion.language as hl
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import join_branch_layouts


def _apply(source: str) -> tuple[str, str]:
    """``source`` as printed, and after the transform op alone."""
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            join_branch_layouts(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


_UNKNOWN = "memref<4x?xf32, strided<[?, ?], offset: ?>>"


def _branch(then: str, other: str, result: str = _UNKNOWN) -> str:
    """An ``scf.if`` yielding ``%a`` of layout ``then`` or ``%b`` of ``other``."""
    a, b = (f"memref<4x?xf32{layout}>" for layout in (then, other))
    return f"""
func.func @f(%a: {a}, %b: {b}, %p: i1, %i: index) -> f32 {{
  %r = scf.if %p -> ({result}) {{
    %c = memref.cast %a : {a} to {result}
    scf.yield %c : {result}
  }} else {{
    %c = memref.cast %b : {b} to {result}
    scf.yield %c : {result}
  }}
  %v = memref.load %r[%i, %i] : {result}
  return %v : f32
}}
"""


@pytest.mark.parametrize(
    ("then", "other", "joined"),
    [
        (", strided<[64, 1], offset: ?>", ", strided<[32, 1]>", "[?, 1], offset: ?"),
        (
            ", strided<[64, 1], offset: 8>",
            ", strided<[64, 2], offset: 8>",
            "[64, ?], offset: 8",
        ),
        (", strided<[64, 1], offset: ?>", "", "[?, 1], offset: ?"),
        (", strided<[64, 1]>", ", strided<[64, 2]>", "[64, ?]"),
    ],
    ids=["inner_stride", "outer_stride", "identity_layout", "offset_of_0"],
)
def test_result_has_what_the_branches_agree_in(
    then: str, other: str, joined: str
) -> None:
    _, after = _apply(_branch(then, other))
    assert f"scf.if %arg2 -> (memref<4x?xf32, strided<{joined}>>)" in after
    # Its uses see the type they had.
    assert f"memref.load %cast[%arg3, %arg3] : {_UNKNOWN}" in after


def test_branch_in_a_branch() -> None:
    """The inner one first: the outer one takes over what it finds."""
    inner = "memref<4x?xf32, strided<[64, 1], offset: ?>>"
    _, after = _apply(f"""
func.func @f(%a: {inner}, %b: memref<4x?xf32>, %p: i1) -> {_UNKNOWN} {{
  %ca = memref.cast %a : {inner} to {_UNKNOWN}
  %cb = memref.cast %b : memref<4x?xf32> to {_UNKNOWN}
  %r = scf.if %p -> ({_UNKNOWN}) {{
    %s = scf.if %p -> ({_UNKNOWN}) {{
      scf.yield %ca : {_UNKNOWN}
    }} else {{
      scf.yield %cb : {_UNKNOWN}
    }}
    scf.yield %s : {_UNKNOWN}
  }} else {{
    scf.yield %ca : {_UNKNOWN}
  }}
  return %r : {_UNKNOWN}
}}
""")
    joined = "(memref<4x?xf32, strided<[?, 1], offset: ?>>)"
    assert after.count(f"scf.if %arg2 -> {joined}") == 2


@pytest.mark.parametrize(
    "source",
    [
        _branch(", strided<[64, 2], offset: 1>", ", strided<[32, 1]>"),
        _branch(", strided<[?, ?], offset: ?>", ", strided<[32, 1]>"),
        _branch(
            ", strided<[64, 1], offset: ?>",
            ", strided<[32, 1]>",
            "memref<4x?xf32, strided<[?, 1], offset: ?>>",
        ),
        """
func.func @f(%a: tensor<4xf32>, %b: tensor<4xf32>, %p: i1) -> (tensor<4xf32>, f32) {
  %c = arith.constant 1.0 : f32
  %r, %s = scf.if %p -> (tensor<4xf32>, f32) {
    scf.yield %a, %c : tensor<4xf32>, f32
  } else {
    scf.yield %b, %c : tensor<4xf32>, f32
  }
  return %r, %s : tensor<4xf32>, f32
}
""",
    ],
    ids=["nothing_in_common", "unknown_in_a_branch", "known_already", "no_buffers"],
)
def test_other_branches_are_unchanged(source: str) -> None:
    before, after = _apply(source)
    assert after == before


def _part_of_a_tile(width: int) -> str:
    """A buffer of 64 elements out of an ``scf.if``, read by vectors of ``width``."""
    result = "memref<64xf32, strided<[?], offset: ?>>"
    return f"""
func.func @f(%a: memref<64xf32, strided<[1], offset: ?>>, %b: memref<64xf32>, %p: i1,
             %i: index) -> vector<{width}xf32> {{
  %z = arith.constant 0.0 : f32
  %r = scf.if %p -> ({result}) {{
    %c = memref.cast %a : memref<64xf32, strided<[1], offset: ?>> to {result}
    scf.yield %c : {result}
  }} else {{
    %c = memref.cast %b : memref<64xf32> to {result}
    scf.yield %c : {result}
  }}
  %v = vector.transfer_read %r[%i], %z {{in_bounds = [true]}}
      : {result}, vector<{width}xf32>
  return %v : vector<{width}xf32>
}}
"""


def test_buffer_read_in_pieces_is_left() -> None:
    """LLVM handles the reads by elements better there (see ``join_branch_layouts``)."""
    before, after = _apply(_part_of_a_tile(16))
    assert after == before
    _, after = _apply(_part_of_a_tile(64))
    assert "scf.if %arg2 -> (memref<64xf32, strided<[1], offset: ?>>)" in after


def _row_sums(x: Tensor, condition: Tensor) -> Tensor:
    out = torch.empty([x.size(0)])
    for r in hl.grid(x.size(0)):
        acc = hl.zeros([], dtype=torch.float32)
        for c in hl.tile(x.size(1)):
            acc = acc + x[r, c].sum()
        out[r] = acc
    return out


def _scaled_if(x: Tensor, condition: Tensor) -> Tensor:
    """Rows updated in place, or left as they are."""
    for r, c in hl.tile(x.shape, block_size=[1, hl.register_block_size(x.size(1))]):
        if condition[r.begin] > 0:
            x[r, c] = x[r, c] * 2.0
    return x


def _kernel(fn, tile: int) -> helion.Kernel:
    config = helion.Config(block_sizes=[tile])
    return helion.kernel(fn, static_shapes=True, backend="mlir", config=config)


def _expected(fn, x: Tensor, condition: Tensor) -> Tensor:
    if fn is _row_sums:
        return x.sum(1)
    return torch.where(condition[:, None] > 0, x * 2, x)


def _operands(columns: int) -> tuple[Tensor, Tensor]:
    generator = torch.Generator().manual_seed(0)
    x = torch.randint(-9, 10, (4, columns), generator=generator).float()
    return x, torch.tensor([1, 0, 0, 1])


@pytest.mark.parametrize(
    ("fn", "buffer"),
    # A part of a padded tile, which is summed up, and a tile, which is copied out.
    [(_row_sums, "memref<128xf32"), (_scaled_if, "memref<1x?xf32")],
)
def test_tiles_that_dont_divide_a_row_keep_their_stride(fn, buffer: str) -> None:
    lowered = lower_opt_with_amx(
        generate_mlir(_kernel(fn, 1024), list(_operands(4097))),
        fn.__name__,
        lambda stage, _: "strided_copies_to_linalg" in stage,
    )
    results = re.findall(r"scf.if [^\n]*-> \(([^\n]*)\) \{", str(lowered[0]))
    results = [result for result in results if buffer in result]
    assert results
    for result in results:
        # A unit stride, or the identity layout (bufferization may give that).
        assert "1], offset" in result or "1]>" in result or "strided" not in result


@pytest.mark.parametrize(
    ("columns", "tile"), [(600, 256), (600, 200), (4097, 1024), (30, 64), (257, 256)]
)
@pytest.mark.parametrize("fn", [_row_sums, _scaled_if])
def test_tiles_that_dont_divide_a_row(fn, columns: int, tile: int) -> None:
    x, condition = _operands(columns)
    expected = _expected(fn, x, condition)
    assert torch.equal(_kernel(fn, tile)(x, condition), expected)
