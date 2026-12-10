"""``widen_amx_register_tiles``: AMX contractions of one block of rows in VNNI
layout get 16 x 64 register tiles where the columns are a multiple of 64; other
ops keep lighthouse's tiles. The transform tests force AMX on through
lighthouse's ``TargetInfo.override``; the numeric tests run on AMX hosts only."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import helion
import helion.language as hl
from lighthouse.dialects.transform.transform_ext.utils import tile_size_analysis as tsa
from lighthouse.execution.target import TargetInfo
from lighthouse.schedule.builders import schedule_boilerplate
import lighthouse.transform as lh_transform
from mlir import ir
from mlir.dialects import transform
import pytest
import torch
from torch import Tensor

from tests.harness import amx_features
from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import AMX_OFF_ATTR_NAME
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import widen_amx_register_tiles

if TYPE_CHECKING:
    from collections.abc import Sequence

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)

_CONTRACT = """
func.func @f(%a: tensor<{a}x{t}>, %b: tensor<{b}x{t}>, %c: tensor<{c}xf32>)
    -> tensor<{c}xf32> {{
  %r = linalg.contract indexing_maps = [
      affine_map<({dims}) -> ({lhs})>, affine_map<({dims}) -> ({rhs})>,
      affine_map<({dims}) -> ({out})>]
      ins(%a, %b : tensor<{a}x{t}>, tensor<{b}x{t}>)
      outs(%c : tensor<{c}xf32>) -> tensor<{c}xf32>
  return %r : tensor<{c}xf32>
}}
"""


def _vnni(rows: int | str, columns: int | str, t: str = "bf16") -> str:
    """``out[m, n] = sum_{k, v} a[m, k, v] b[k, n, v]``, K = 32."""
    return _CONTRACT.format(
        a=f"{rows}x16x2",
        b=f"16x{columns}x2",
        c=f"{rows}x{columns}",
        t=t,
        dims="m, n, k, v",
        lhs="m, k, v",
        rhs="k, n, v",
        out="m, n",
    )


# The prepacked decode GEMM's ``mcv,bcnv->mbn``: a tile of one panel.
VNNI_MBN = _CONTRACT.format(
    a="16x16x2",
    b="1x16x64x2",
    c="16x1x64",
    t="bf16",
    dims="m, b, n, c, v",
    lhs="m, c, v",
    rhs="b, c, n, v",
    out="m, b, n",
)
# A flat (not VNNI) x @ w of 16 rows.
FLAT = _CONTRACT.format(
    a="16x32",
    b="32x64",
    c="16x64",
    t="bf16",
    dims="m, n, k",
    lhs="m, k",
    rhs="k, n",
    out="m, n",
)


def _apply(source: str, *, amx: bool = True) -> str:
    with (
        TargetInfo.override(features=amx_features(amx)),
        ir.Context(),
        ir.Location.unknown(),
    ):
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            widen_amx_register_tiles(
                lh_transform.match_op(named_seq.bodyTarget, "func.func")
            )
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


def _tile_sizes(text: str) -> list[list[int]]:
    found = re.findall(r"transform_ext\.tile_sizes = array<i64: ([^>]*)>", text)
    return [[int(s) for s in sizes.split(", ")] for sizes in found]


def _lighthouse_sizes(source: str) -> list[int]:
    """Lighthouse's own ``register_parallel`` sizes of the contraction, with AMX."""
    with (
        TargetInfo.override(features=amx_features()),
        ir.Context(),
        ir.Location.unknown(),
    ):
        module = ir.Module.parse(source)
        contract = next(
            op
            for op in module.body.operations[0].regions[0].blocks[0].operations
            if op.name == "linalg.contract"
        )
        sizes = tsa.compute_tile_sizes(
            contract, strategy="register_parallel", target=TargetInfo.host()
        )
    assert sizes is not None
    return sizes


@pytest.mark.parametrize(
    ("source", "columns"),
    [
        (_vnni(16, 64), 1),
        (_vnni(16, 128), 1),
        (_vnni(1, 64), 1),
        (VNNI_MBN, 2),
    ],
    ids=["16x64", "16x128", "1x64", "mbn"],
)
def test_widens_columns_of_one_block_of_rows(source: str, columns: int) -> None:
    """Lighthouse's sizes with the columns dim (``columns``) at 64, not 32."""
    expected = _lighthouse_sizes(source)
    assert expected[columns] == 32
    expected[columns] = 64
    assert _tile_sizes(_apply(source)) == [expected]


@pytest.mark.parametrize(
    "source",
    [
        _vnni(32, 64),  # two blocks of rows: lighthouse's 2 x 2 blocks
        _vnni(17, 64),
        _vnni(16, 32),  # columns of one register tile already
        _vnni(16, 96),  # not a multiple of 64
        _vnni(16, 16),
        _vnni("?", 64),  # rows unknown
        _vnni(16, "?"),  # columns unknown
        _vnni(16, 64, t="f32"),  # not AMX
        FLAT,  # not VNNI
    ],
    ids=[
        "32_rows",
        "17_rows",
        "32_cols",
        "96_cols",
        "16_cols",
        "dyn_rows",
        "dyn_cols",
        "f32",
        "flat",
    ],
)
def test_leaves_other_contractions(source: str) -> None:
    assert _apply(source) == _parsed(source)


def test_leaves_contractions_without_amx() -> None:
    assert _apply(_vnni(16, 64), amx=False) == _parsed(_vnni(16, 64))


@pytest.mark.parametrize(
    "attribute",
    [AMX_OFF_ATTR_NAME, "transform_ext.tile_sizes = array<i64: 4, 4, 4, 4>"],
    ids=["amx_off", "annotated"],
)
def test_leaves_marked_contractions(attribute: str) -> None:
    source = _vnni(16, 64).replace(
        "]\n      ins(%a, %b", f"] {{{attribute}}}\n      ins(%a, %b", 1
    )
    assert _apply(source) == _parsed(source)


# --- Lowered kernels ----------------------------------------------------------


def _small(*shape: int) -> Tensor:
    """Small integers: products and sums of them are exact."""
    return torch.randint(-1, 2, shape).to(torch.bfloat16)


def _panels(a3: Tensor, b4: Tensor) -> Tensor:
    """The prepacked GEMM's form: ``a3`` ``[M, K/2, 2]``, ``b4`` VNNI panels
    ``[N/P, K/2, P, 2]``, tiles of one panel over all of K."""
    m = a3.size(0)
    panels, _, panel, _ = b4.shape
    out = torch.empty([m, panels, panel], dtype=a3.dtype, device=a3.device)
    for tile_m, tile_p in hl.tile([m, panels]):
        acc = hl.zeros([tile_m, tile_p, panel], dtype=torch.float32)
        for tile_k in hl.tile(a3.size(1)):
            acc = acc + torch.einsum(
                "mcv,bcnv->mbn", a3[tile_m, tile_k, :], b4[tile_p, tile_k, :, :]
            )
        out[tile_m, tile_p, :] = acc.to(a3.dtype)
    return out


def _kernel(body: object, block_sizes: Sequence[int] = ()) -> helion.Kernel:
    return helion.kernel(
        body,
        static_shapes=True,
        backend="mlir",
        config=helion.Config(block_sizes=list(block_sizes)),
    )


def _panel_args(m: int, panel: int, panels: int = 2, k: int = 128) -> list[Tensor]:
    return [_small(m, k // 2, 2), _small(panels, k // 2, panel, 2)]


@pytest.mark.isolated
@pytest.mark.parametrize("panel", [64, 128])
def test_panel_gemm_of_16_rows_has_wide_register_tiles(panel: int) -> None:
    """A register tile's K loop takes four 16 x 16 blocks (64 columns; a loop
    goes over the panel's register tiles), all on AMX: lighthouse's 16 x 32
    tile took two."""
    args = _panel_args(16, panel)
    lowered = lower_opt_with_amx(
        generate_mlir(_kernel(_panels, (16, 1, 64)), args),
        "_panels",
        lambda stage, _: "x86.vector_contract_to_amx_dot_product" in stage,
    )
    assert lowered is not None
    before, after = lowered[0], str(lowered[1])
    products = before.count("vector.contract")
    assert products == 4
    assert after.count("x86.amx.tile_mulf") == products
    assert "vector.contract" not in after


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize(
    ("m", "panel", "tiles"),
    [
        (16, 64, (16, 1, 64)),
        (16, 128, (16, 1, 32)),
        (8, 64, (8, 1, 64)),  # rows padded to a block
        (40, 64, (16, 1, 64)),  # a partial last row tile
        (32, 64, (32, 1, 64)),  # two blocks of rows: lighthouse's tiles
    ],
    ids=str,
)
def test_panel_gemm_is_exact(m: int, panel: int, tiles: tuple[int, ...]) -> None:
    torch.manual_seed(0)
    a3, b4 = _panel_args(m, panel, panels=3, k=256)
    out = _kernel(_panels, tiles)(a3, b4)
    expected = torch.einsum("mcv,bcnv->mbn", a3.double(), b4.double())
    assert torch.equal(out.double(), expected)
