"""AMX register tiles of other than 2x2 blocks.

After a K loop, upstream's AMX rewrite goes over the rows of the tile in a loop
bounded by its columns, always over columns 0 to 31: for a flat (not VNNI) RHS always,
for a VNNI one if the result isn't written to memory directly (a chain of GEMMs).
A plain GEMM with M = 16 ran past two stack buffers: a crash, or a right result by
luck, so the IR is checked too. ``write_accumulator_results`` gives VNNI loops the
path without that loop, ``clamp_loops_to_buffers`` ends it at the last row, and
``widen_misread_amx_operands`` keeps off AMX what neither makes right."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.execution.target import TargetInfo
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
from helion_mlir_backend._compiler.mlir_transforms import clamp_loops_to_buffers

if TYPE_CHECKING:
    from collections.abc import Sequence

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)


def _small(*shape: int) -> Tensor:
    """Small integers: products and sums of them are exact."""
    return torch.randint(-1, 2, shape).to(torch.bfloat16)


def _gemm(a: Tensor, b: Tensor) -> Tensor:
    """The plain GEMM: row-major operands."""
    m, k = a.shape
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + a[tile_m, tile_k] @ b[tile_k, tile_n]
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _chain(a: Tensor, b: Tensor, bias: Tensor, out: Tensor) -> Tensor:
    """Two GEMMs into one accumulator starting from ``bias``."""
    for tile in hl.tile(out.size(0), block_size=1):
        acc = bias[:, :].to(torch.float32)
        for t in hl.static_range(2):
            acc = acc + torch.einsum(
                "mcv,cnv->mn", a[t, :, :, :], b[tile.begin, t, :, :, :]
            )
        out[tile.begin, :, :] = acc.to(out.dtype)
    return out


def _two_per_step(a: Tensor, b: Tensor, out: Tensor) -> Tensor:
    """Two GEMMs from zeros per iteration of a long sequential loop."""
    steps = out.size(1)
    for tile in hl.tile(out.size(0), block_size=1):
        for step in hl.tile(steps, block_size=1):
            for s in hl.static_range(2):
                acc = hl.zeros([16, 16], dtype=torch.float32)
                acc = acc + torch.einsum("mcv,cnv->mn", a[s, :, :, :], b[s, :, :, :])
                out[tile.begin, step.begin, s, :, :] = acc.to(out.dtype)
    return out


def _kernel(body: object, block_sizes: Sequence[int] = ()) -> helion.Kernel:
    return helion.kernel(
        body,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=list(block_sizes)),
    )


def _out_of_bounds_loops(text: str) -> list[str]:
    """The ``scf.for`` loops whose constant bound exceeds the rows of a buffer loaded
    or stored at their variable."""
    constants = dict(re.findall(r"(%c\w+) = arith.constant (\d+) : index", text))
    found = []
    for match in re.finditer(r"scf\.for (%\w+) = %c0\w* to (%c\w+) step", text):
        bound = int(constants.get(match[2], 0))
        body = text[match.end() : text.find("scf.for", match.end())]
        rows = re.findall(
            rf"vector\.(?:load|store) [^\n]*\[{match[1]}, %c\w+\] : memref<(\d+)x", body
        )
        if any(int(size) < bound for size in rows):
            found.append(match[0])
    return found


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("shape", "tiles"),
    [
        ((16, 33, 64), (32, 32, 64)),  # 16 rows: the default tiles are clamped
        ((16, 64, 128), (32, 64, 128)),
        ((16, 64, 256), (32, 64, 128)),  # the tile is read again per K tile
        ((64, 32, 64), (16, 32, 64)),
        ((64, 64, 64), (32, 32, 64)),  # 2x2 blocks: as before
    ],
    ids=["m16_n33", "m16_n64", "m16_k_tiles", "16_row_tiles", "2x2"],
)
def test_plain_gemm_stays_on_amx_within_its_buffers(
    shape: tuple[int, int, int], tiles: tuple[int, int, int]
) -> None:
    m, n, k = shape
    args = [torch.empty(m, k, dtype=torch.bfloat16), torch.empty(k, n).bfloat16()]
    lowered = lower_opt_with_amx(
        generate_mlir(_kernel(_gemm, tiles), args),
        "_gemm",
        lambda stage, _: "convert-linalg-to-loops" in stage,
    )
    assert lowered is not None
    text = str(lowered[1])
    assert "x86.amx.tile_mulf" in text
    assert _out_of_bounds_loops(text) == []


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize(
    ("m", "n", "k", "tiles"),
    [
        (16, 33, 64, (32, 32, 64)),
        (16, 64, 64, (32, 64, 64)),
        (16, 128, 33, (32, 64, 33)),
        (16, 512, 128, (32, 128, 64)),
        (16, 128, 512, (32, 64, 128)),
        (64, 32, 64, (16, 32, 64)),
        (48, 96, 128, (16, 64, 64)),
    ],
    ids=str,
)
def test_plain_gemm_of_16_rows_is_exact(
    m: int, n: int, k: int, tiles: tuple[int, int, int]
) -> None:
    torch.manual_seed(0)
    a, b = _small(m, k), _small(k, n)
    out = _kernel(_gemm, tiles)(a, b)
    assert torch.equal(out, (a.double() @ b.double()).to(out.dtype))


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("rows", "columns"),
    [(16, 16), (16, 32), (32, 16), (32, 32), (16, 64), (16, 128)],
    ids=str,
)
def test_chain_stays_on_amx(rows: int, columns: int) -> None:
    """Every product of the chain, as off AMX the results are right, too."""
    args = [
        torch.empty(2, rows, 32, 2, dtype=torch.bfloat16),
        torch.empty(4, 2, 32, columns, 2, dtype=torch.bfloat16),
        torch.empty(rows, columns, dtype=torch.bfloat16),
        torch.empty(4, rows, columns, dtype=torch.bfloat16),
    ]
    lowered = lower_opt_with_amx(
        generate_mlir(_kernel(_chain), args),
        "_chain",
        lambda stage, _: "x86.vector_contract_to_amx_dot_product" in stage,
    )
    assert lowered is not None
    before, after = lowered[0], str(lowered[1])
    products = before.count("vector.contract")
    assert products
    assert after.count("x86.amx.tile_mulf") == products
    assert "vector.contract" not in after


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize(
    ("rows", "columns"),
    [(16, 16), (16, 32), (32, 16), (32, 32), (48, 48), (64, 64), (16, 64), (16, 128)],
    ids=str,
)
def test_chain_starts_from_its_accumulator(rows: int, columns: int) -> None:
    """32 rows by 16 columns were silently wrong, 16 rows crashed. 16 rows on 64
    or more columns: 16 x 64 register tiles (``widen_amx_register_tiles``)."""
    torch.manual_seed(0)
    a, b = _small(2, rows, 32, 2), _small(4, 2, 32, columns, 2)
    bias = _small(rows, columns) * 8 + 1
    out = torch.zeros(4, rows, columns, dtype=torch.bfloat16)
    _kernel(_chain)(a, b, bias, out)
    expected = torch.einsum("tmcv,btcnv->bmn", a.double(), b.double()) + bias.double()
    assert torch.equal(out.double(), expected)


@amx_host_only
@pytest.mark.isolated
def test_buffers_in_a_long_loop_do_not_grow_the_stack() -> None:
    """Their allocations leave the loop (``hoist_allocas``): 1e5 iterations of 1 KiB
    would not fit a thread's stack."""
    torch.manual_seed(0)
    a, b = _small(2, 16, 64, 2), _small(2, 64, 16, 2)
    out = torch.zeros(1, 100_000, 2, 16, 16, dtype=torch.bfloat16)
    _kernel(_two_per_step)(a, b, out)
    expected = torch.einsum("smcv,scnv->smn", a.double(), b.double())
    assert torch.equal(out[0, 0].double(), expected)
    assert torch.equal(out[0, -1].double(), expected)


_LOOP = """
func.func @f(%b: memref<{rows}x32xf32>, %other: memref<8x32xf32>, %n: index) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c32 = arith.constant 32 : index
  %v = arith.constant dense<0.0> : vector<16xf32>
  scf.for %i = {loop} {{
    {body}
  }}
  return
}}
"""
_STORE = "vector.store %v, %b[%i, %c0] : memref<{}x32xf32>, vector<16xf32>"


def _clamped(rows: str, loop: str, body: str) -> tuple[str, str]:
    """The function before and after the step, as text."""
    source = _LOOP.format(rows=rows, loop=loop, body=body)
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        before = str(module)
        with schedule_boilerplate() as (schedule, named_seq):
            clamp_loops_to_buffers(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return before, str(module)


def test_clamp_stops_a_loop_at_the_last_row() -> None:
    _, after = _clamped("16", "%c0 to %c32 step %c1", _STORE.format(16))
    bound = re.search(r"scf\.for %\w+ = %\w+ to (%\w+) step", after)
    assert bound is not None
    assert f"{bound[1]} = arith.constant 16 : index" in after


@pytest.mark.parametrize(
    ("rows", "loop", "body"),
    [
        ("32", "%c0 to %c32 step %c1", _STORE.format(32)),  # in bounds
        ("?", "%c0 to %c32 step %c1", _STORE.format("?")),  # unknown rows
        ("16", "%c0 to %n step %c1", _STORE.format(16)),  # unknown bound
        ("16", "%c1 to %c32 step %c1", _STORE.format(16)),  # not from 0
        (  # a row index that isn't the variable
            "16",
            "%c0 to %c32 step %c1",
            "vector.store %v, %b[%c0, %i] : memref<16x32xf32>, vector<16xf32>",
        ),
    ],
    ids=["in_bounds", "dynamic_rows", "dynamic_bound", "offset", "column"],
)
def test_clamp_leaves_other_loops(rows: str, loop: str, body: str) -> None:
    before, after = _clamped(rows, loop, body)
    assert after == before
