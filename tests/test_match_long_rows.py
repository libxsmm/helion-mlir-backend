"""``tile_long_rows``: copies and fills of long rows, and long elementwise ops, are
loops over pieces before the register tiling stage unrolls them. Unrolled whole, they are chains of writes, and the
time bufferization takes grows with the cube of a chain's length. AMX is forced on
through lighthouse's ``TargetInfo.override``; the numeric test runs on AMX hosts only."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
import lighthouse.dialects as lh_dialects
from lighthouse.execution.target import TargetInfo
from mlir import ir
import pytest
import torch
from torch import Tensor

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.helion_transforms import tile_long_rows

if TYPE_CHECKING:
    from collections.abc import Iterator

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)

_COPY = """
func.func @f(%a: {t}, %b: {t}) -> {t} {{
  %r = linalg.copy {attrs} ins(%a : {t}) outs(%b : {t}) -> {t}
  return %r : {t}
}}
"""
_FILL = """
func.func @f(%v: {e}, %b: {t}) -> {t} {{
  %r = linalg.fill ins(%v : {e}) outs(%b : {t}) -> {t}
  return %r : {t}
}}
"""


def _copy(shape: str, element: str = "bf16", attrs: str = "") -> str:
    return _COPY.format(t=f"tensor<{shape}x{element}>", attrs=attrs)


def _fill(shape: str, element: str = "bf16") -> str:
    return _FILL.format(t=f"tensor<{shape}x{element}>", e=element)


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        lh_dialects.register_and_load()
        schedule = tile_long_rows()
        module = ir.Module.parse(source)
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


@pytest.mark.parametrize(
    ("source", "op", "piece"),
    [
        (_copy("4096"), "copy", 1024),
        (_fill("4096"), "fill", 1024),
        (_copy("131072"), "copy", 1024),
        (_copy("2080"), "copy", 416),  # 5 pieces of 13 vectors
        (_copy("2496"), "copy", 832),
    ],
    ids=["copy", "fill", "long", "2080", "2496"],
)
def test_loops_over_long_rows(source: str, op: str, piece: int) -> None:
    text = _apply(source)
    assert text.count("scf.for") == 1
    assert f"step %c{piece}" in text
    assert text.count(f"linalg.{op}") == 1
    assert (
        f"outs(%extracted_slice{'_0' if op == 'copy' else ''} : tensor<{piece}x" in text
    )
    assert "tile_sizes" not in text


@pytest.mark.parametrize(
    "source",
    [
        _copy("1024"),
        _fill("1024"),
        _copy("?"),
        _copy("2x4096"),
        _copy("2053"),  # a prime: the last piece would be masked
        _copy("4096", attrs="{transform_ext.tile_sizes = array<i64: 64>}"),
    ],
    ids=["short_copy", "short_fill", "runtime", "2d", "prime", "annotated"],
)
def test_leaves_other_copies_and_fills(source: str) -> None:
    assert _apply(source) == _parsed(source)


def _elementwise(shape: str, element: str = "f32", out: str = "identity") -> str:
    """``exp`` of a tensor, written in the order of the loops or, with ``out``
    ``"swapped"``, with the two dims swapped."""
    rank = shape.count("x") + 1
    dims = [f"d{i}" for i in range(rank)]
    written = dims if out == "identity" else [dims[1], dims[0]]
    source = f"tensor<{shape}x{element}>"
    sizes = shape.split("x")
    if out == "swapped":
        sizes.reverse()
    result = f"tensor<{'x'.join(sizes)}x{element}>"
    maps = ", ".join(
        f"affine_map<({', '.join(dims)}) -> ({', '.join(d)})>" for d in (dims, written)
    )
    kinds = ", ".join(['"parallel"'] * rank)
    return f"""
func.func @f(%a: {source}, %b: {result}) -> {result} {{
  %r = linalg.generic {{indexing_maps = [{maps}], iterator_types = [{kinds}]}}
      ins(%a : {source}) outs(%b : {result}) {{
  ^bb0(%x: {element}, %y: {element}):
    %e = math.exp %x : {element}
    linalg.yield %e : {element}
  }} -> {result}
  return %r : {result}
}}
"""


@pytest.mark.parametrize(
    ("source", "tile"),
    [
        (_elementwise("128x32"), "8x32"),  # 2 vectors a row
        (_elementwise("4096"), "256"),
        (_elementwise("4x2048"), "256"),  # both dims in loops
        (_elementwise("3x32x64x2", "bf16"), "4x64x2"),  # 4 vectors a row
        (_fill("128x32", "f32"), "8x32"),
    ],
    ids=["2d", "1d", "wide_rows", "4d", "fill"],
)
def test_loops_over_long_elementwise_ops(source: str, tile: str) -> None:
    text = _apply(source)
    assert "scf.for" in text
    assert "tile_sizes" not in text
    op = next(line for line in text.splitlines() if " = linalg." in line)
    assert re.search(rf"outs\(%\w+ : tensor<(1x)*{tile}x(f32|bf16)>\)", op)


@pytest.mark.parametrize(
    "source",
    [
        _elementwise("32x32"),  # 64 vectors
        _elementwise("?x32"),
        _elementwise("128x32", out="swapped"),
        _elementwise("128x33"),  # the rows' last vector would be masked
    ],
    ids=["64_vectors", "runtime", "transposed", "masked"],
)
def test_leaves_other_elementwise_ops(source: str) -> None:
    assert _apply(source) == _parsed(source)


# --- A padded operand tile's rows ---------------------------------------------


def _panels(a3: Tensor, b4: Tensor) -> Tensor:
    """A GEMM on VNNI panels, ``a3`` ``[M, K/2, 2]`` and ``b4`` ``[N/P, K/2, P, 2]``:
    tiles of all of K, the last one's rows padded."""
    m, pairs, _ = a3.shape
    panels, _, panel, _ = b4.shape
    out = torch.empty([m, panels, panel], dtype=a3.dtype, device=a3.device)
    for tile_m, tile_p in hl.tile([m, panels]):
        acc = hl.zeros([tile_m, tile_p, panel], dtype=torch.float32)
        for tile_k in hl.tile(pairs):
            acc = acc + torch.einsum(
                "mcv,bcnv->mbn", a3[tile_m, tile_k, :], b4[tile_p, tile_k, :, :]
            )
        out[tile_m, tile_p, :] = acc.to(a3.dtype)
    return out


def _case(m: int) -> tuple[helion.Kernel, list[Tensor]]:
    """Tiles of 32 rows over 2048 K pairs: the last rows' padded copies are 4096
    elements long."""
    pairs = 2048
    kernel = helion.kernel(
        _panels,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=[32, 1, pairs]),
    )
    torch.manual_seed(0)
    args = [
        torch.randint(-1, 2, shape).to(torch.bfloat16)
        for shape in ((m, pairs, 2), (2, pairs, 32, 2))
    ]
    return kernel, args


def _blocks(op: ir.Operation) -> Iterator[ir.Block]:
    for region in op.regions:
        for block in region.blocks:
            yield block
            for inner in block.operations:
                yield from _blocks(inner.operation)


def _longest_write_chain(module: ir.Module) -> int:
    """The most writes in a row in one block, each into the result of the one
    before."""
    longest = 0
    for block in _blocks(module.operation):
        length: dict[ir.Value, int] = {}
        for op in block.operations:
            name = op.operation.name
            if name in ("tensor.insert_slice", "vector.transfer_write"):
                for result in op.operation.results:
                    writes = length.get(op.operation.operands[1], 0) + 1
                    length[result] = writes
                    longest = max(longest, writes)
    return longest


@pytest.mark.isolated
def test_padded_rows_are_no_long_chains_for_bufferization() -> None:
    """The copies of the last tile's rows, 128 vectors each, reached bufferization as
    chains of 128 writes; the longest left are the register tiles' (64 vectors of
    32 x 32 in f32, and the 4 an AMX block of them returns)."""
    kernel, args = _case(40)
    chains = []

    def until(stage: str, module: ir.Module) -> bool:
        chains.append(_longest_write_chain(module))
        return "one-shot-bufferize" in stage

    assert lower_opt_with_amx(generate_mlir(kernel, args), "_panels", until)
    assert 64 <= max(chains) < 128


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize("m", [1, 17, 40])
def test_padded_long_rows_match_reference(m: int) -> None:
    """Small integers: products and sums are exact in f32, then rounded once."""
    kernel, (a3, b4) = _case(m)
    expected = torch.einsum("mcv,bcnv->mbn", a3.double(), b4.double())
    assert torch.equal(kernel(a3, b4), expected.to(torch.bfloat16))
