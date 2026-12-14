"""``read_from_tiles``: a tile updated part by part and stored back is read from the
tile, not from the tensor around it, so that bufferization updates it in place: the f32
accumulator of a GEMM's partial row tile, whose AMX blocks of rows are computed one by
one, was copied into a buffer and back per K chunk. AMX is forced on through
lighthouse's ``TargetInfo.override``; the numeric test runs on AMX hosts only."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.execution.target import TargetInfo
from mlir import ir
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.helion_transforms import read_from_tiles

if TYPE_CHECKING:
    from collections.abc import Sequence

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)

# A 32 x 32 tile of %a at (%i, %j): its first 16 rows are doubled and stored into it,
# then ``{second}`` makes %r, stored at its other rows.
_TILE = """
func.func @f(%a: tensor<{rows}x64xf32>, %i: index, %j: index, %n: index)
    -> tensor<{rows}x64xf32> {{
  %p = arith.constant 0.0 : f32
  %c0 = arith.constant 0 : index
  %e = tensor.empty() : tensor<16x32xf32>
  %tile = tensor.extract_slice %a[%i, %j] [32, 32] [{stride}, 1]
      : tensor<{rows}x64xf32> to tensor<32x32xf32>
  %u = vector.transfer_read %a[%i, %j], %p {{in_bounds = [true, true]}}
      : tensor<{rows}x64xf32>, vector<16x32xf32>
  %v = arith.addf %u, %u : vector<16x32xf32>
  %first = vector.transfer_write %v, %e[%c0, %c0] {{in_bounds = [true, true]}}
      : vector<16x32xf32>, tensor<16x32xf32>
  {store}
  {second}
  %done = tensor.insert_slice %r into %one[16, 0] [16, 32] [1, 1]
      : tensor<16x32xf32> into tensor<32x32xf32>
  %out = tensor.insert_slice %done into %a[%i, {out}] [32, 32] [{stride}, 1]
      : tensor<32x32xf32> into tensor<{rows}x64xf32>
  return %out : tensor<{rows}x64xf32>
}}
"""
_STORE = """%one = tensor.insert_slice %first into %tile[0, 0] [16, 32] [1, 1]
      : tensor<16x32xf32> into tensor<32x32xf32>"""
_SLICE = """%k = affine.apply affine_map<()[s0] -> (s0 + {by})>()[%i]
  %r = tensor.extract_slice %a[%k, %j] [16, 32] [1, 1]
      : tensor<{rows}x64xf32> to tensor<16x32xf32>"""


def _tile(
    *,
    rows: str = "?",
    by: int = 16,
    stride: int = 1,
    out: str = "%j",
    store: str = _STORE,
    second: str = _SLICE,
) -> str:
    second = second.format(rows=rows, by=by)
    return _TILE.format(rows=rows, stride=stride, out=out, store=store, second=second)


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        schedule = read_from_tiles()
        module = ir.Module.parse(source)
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


def _reads_of_argument(text: str) -> int:
    """The slices and vector reads of ``%a``."""
    return len(re.findall(r"(?:extract_slice|transfer_read) %arg0\[", text))


def test_reads_the_tile() -> None:
    """The first rows are read from the tile, the others from its value after the
    first were stored; only the tile itself is still a slice of the tensor."""
    text = _apply(_tile())
    assert _reads_of_argument(text) == 1
    assert "vector.transfer_read %extracted_slice[" in text
    assert "tensor.extract_slice %inserted_slice[16, 0] [16, 32]" in text


def test_reads_the_tile_in_branches() -> None:
    second = """%k = affine.apply affine_map<()[s0] -> (s0 + 16)>()[%i]
  %past = arith.cmpi sle, %n, %c0 : index
  %s = tensor.extract_slice %a[%k, %j] [16, 32] [1, 1]
      : tensor<{rows}x64xf32> to tensor<16x32xf32>
  %r = scf.if %past -> (tensor<16x32xf32>) {{
    scf.yield %s : tensor<16x32xf32>
  }} else {{
    %x = vector.transfer_read %a[%k, %j], %p {{in_bounds = [true, true]}}
        : tensor<{rows}x64xf32>, vector<16x32xf32>
    %y = vector.transfer_write %x, %s[%c0, %c0] {{in_bounds = [true, true]}}
        : vector<16x32xf32>, tensor<16x32xf32>
    scf.yield %y : tensor<16x32xf32>
  }}"""
    text = _apply(_tile(second=second))
    assert _reads_of_argument(text) == 1
    assert "vector.transfer_read %inserted_slice[" in text


def test_leaves_a_read_of_what_its_branch_wrote() -> None:
    """One branch stores other values into the tile's rows before it reads the tensor
    there, the other doesn't."""
    second = """%k = affine.apply affine_map<()[s0] -> (s0 + 16)>()[%i]
  %past = arith.cmpi sle, %n, %c0 : index
  %r = scf.if %past -> (tensor<16x32xf32>) {{
    %two = tensor.insert_slice %first into %one[16, 0] [16, 32] [1, 1]
        : tensor<16x32xf32> into tensor<32x32xf32>
    %x = tensor.extract_slice %a[%k, %j] [16, 32] [1, 1]
        : tensor<{rows}x64xf32> to tensor<16x32xf32>
    scf.yield %x : tensor<16x32xf32>
  }} else {{
    %y = tensor.extract_slice %a[%k, %j] [16, 32] [1, 1]
        : tensor<{rows}x64xf32> to tensor<16x32xf32>
    scf.yield %y : tensor<16x32xf32>
  }}"""
    text = _apply(_tile(second=second))
    assert _reads_of_argument(text) == 2
    then = text.split("scf.if")[1].split("} else {")[0]
    assert _reads_of_argument(then) == 1


def test_reads_a_tile_stored_twice() -> None:
    """The tile is stored after its first rows, and again when all are done."""
    early = """%early = tensor.insert_slice %one into %a[%i, %j] [32, 32] [1, 1]
      : tensor<32x32xf32> into tensor<{rows}x64xf32>
  """
    text = _apply(_tile(second=early + _SLICE))
    assert _reads_of_argument(text) == 1
    assert "tensor.extract_slice %inserted_slice[16, 0] [16, 32]" in text


_WRITE = """%one = vector.transfer_write %v, %tile[%c0, %c0] {in_bounds = [true, true]}
      : vector<16x32xf32>, tensor<32x32xf32>"""
_UNKNOWN = """%r = tensor.extract_slice %a[%n, %j] [16, 32] [1, 1]
      : tensor<{rows}x64xf32> to tensor<16x32xf32>"""


@pytest.mark.parametrize(
    "source",
    [
        _tile(by=8),  # 8 rows were written
        _tile(by=24),  # 8 rows are past the tile
        _tile(second=_UNKNOWN),
        _tile(store=_WRITE),  # a write of another kind
    ],
    ids=["written", "past_the_tile", "unknown_offset", "other_write"],
)
def test_leaves_other_reads(source: str) -> None:
    """Only the read of the first rows, before the write, reads the tile."""
    text = _apply(source)
    assert _reads_of_argument(text) == _reads_of_argument(_parsed(source)) - 1


@pytest.mark.parametrize(
    "source",
    [
        _tile(rows="128"),
        _tile(stride=2),
        _tile(out="%c0"),  # stored elsewhere
    ],
    ids=["static", "strided", "stored_elsewhere"],
)
def test_leaves_other_tiles(source: str) -> None:
    assert _apply(source) == _parsed(source)


def test_read_after_a_loop_wrote_the_tile_keeps_the_old_value() -> None:
    """The loop writes its iteration argument; the slice after it is of the tensor as
    it was before: of the tile, not of the loop's result."""
    store = """%one = scf.for %q = %c0 to %n step %n iter_args(%t = %tile)
      -> (tensor<32x32xf32>) {
    %w = vector.transfer_write %v, %t[%q, %c0] {in_bounds = [true, true]}
        : vector<16x32xf32>, tensor<32x32xf32>
    scf.yield %w : tensor<32x32xf32>
  }"""
    second = """%r = tensor.extract_slice %a[%i, %j] [16, 32] [1, 1]
      : tensor<{rows}x64xf32> to tensor<16x32xf32>"""
    text = _apply(_tile(store=store, second=second))
    assert _reads_of_argument(text) == 1
    assert "tensor.extract_slice %extracted_slice[0, 0] [16, 32]" in text


# --- A GEMM's partial row tile ------------------------------------------------


def _product(a: Tensor, w: Tensor) -> Tensor:
    """``a`` ``[M, K/2, 2]``, M a runtime size, with VNNI panels ``w`` ``[N/P, K/2, P,
    2]``: K in chunks."""
    m = a.size(0)
    panels, columns = hl.specialize(w.size(0)), hl.specialize(w.size(2))
    pairs = hl.specialize(a.size(1))
    hl.specialize(a.size(2))
    hl.specialize(w.size(1))
    hl.specialize(w.size(3))
    out = torch.empty([m, panels, columns], dtype=a.dtype, device=a.device)
    for tile_m, tile_p in hl.tile([m, panels]):
        acc = hl.zeros([tile_m, tile_p, columns], dtype=torch.float32)
        for tile_k in hl.tile(pairs):
            acc = acc + torch.einsum(
                "mcv,bcnv->mbn", a[tile_m, tile_k, :], w[tile_p, tile_k, :, :]
            )
        out[tile_m, tile_p, :] = acc.to(a.dtype)
    return out


def _kernel(block_sizes: Sequence[int]) -> helion.Kernel:
    return helion.kernel(
        _product,
        static_shapes=False,
        backend="mlir",
        config=helion.Config(block_sizes=list(block_sizes)),
    )


def _args(m: int) -> list[Tensor]:
    """Small integers: products and sums of them are exact."""
    torch.manual_seed(m)
    return [
        torch.randint(-1, 2, shape).to(torch.bfloat16)
        for shape in ((m, 128, 2), (2, 128, 64, 2))
    ]


@pytest.mark.isolated
def test_partial_tile_accumulates_in_place() -> None:
    """No f32 buffers but the two versions' accumulators of a whole tile."""
    lowered = lower_opt_with_amx(
        generate_mlir(_kernel([128, 1, 64]), _args(100)),
        "_product",
        lambda stage, _: "one-shot-bufferize" in stage,
    )
    assert lowered is not None
    buffers = re.findall(r"memref\.alloc\(\).*: memref<(\S+)xf32>", str(lowered[1]))
    assert buffers == ["128x1x64"] * 2


@amx_host_only
@pytest.mark.isolated
def test_partial_tiles_match_reference() -> None:
    """Rows that end in the first block of a register tile, in its second, between
    register tiles and between tiles; one compile for all."""
    kernel = _kernel([128, 1, 64])
    for m in (1, 15, 16, 17, 32, 40, 48, 100, 127, 128, 129, 200):
        a, w = _args(m)
        expected = torch.einsum("mcv,bcnv->mbn", a.double(), w.double())
        assert torch.equal(kernel(a, w), expected.to(torch.bfloat16)), m
