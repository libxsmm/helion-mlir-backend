"""The partial tile of a row count that is not a multiple of the tile computed per
AMX block of its padded rows (``skip_padding_contractions``,
``split_padded_contractions``).

Before, the edge register tile of a partial row tile copied two AMX blocks of rows over
all of K into a zero-padded buffer, and register tiles past the row count multiplied
zeros over all of K."""

from __future__ import annotations

import ctypes
import mmap
import re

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

from tests.harness import amx_features
from tests.harness import lower_opt_with_amx

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms import HelionTransformDialect
from helion_mlir_backend._compiler.mlir_transforms import skip_padding_contractions
from helion_mlir_backend._compiler.mlir_transforms import split_padded_contractions

amx_host_only = pytest.mark.skipif(
    not TargetInfo.host().is_supported("amx"), reason="executes AMX code"
)

_TILE_M = 64


def _rows_gemm(a3: Tensor, b4: Tensor) -> Tensor:
    """``a @ b`` of ``a3`` (``[M, K/2, 2]``) and ``b4`` (VNNI panels
    ``[N/P, K/2, P, 2]``), as the prepacked linear of vLLM's CPU path."""
    m, pairs, _ = a3.shape
    panels, _, panel, _ = b4.shape
    pairs = hl.specialize(pairs)
    panel = hl.specialize(panel)
    hl.specialize(b4.size(1))
    hl.specialize(a3.size(2))
    hl.specialize(b4.size(3))
    out = torch.empty([m, panels, panel], dtype=a3.dtype, device=a3.device)
    for tile_m, tile_p in hl.tile([m, panels]):
        acc = hl.zeros([tile_m, tile_p, panel], dtype=torch.float32)
        for tile_k in hl.tile(pairs):
            acc = acc + torch.einsum(
                "mcv,bcnv->mbn", a3[tile_m, tile_k, :], b4[tile_p, tile_k, :, :]
            )
        out[tile_m, tile_p, :] = acc.to(a3.dtype)
    return out


def _kernel(static: bool, pairs: int) -> helion.Kernel:
    return helion.kernel(
        _rows_gemm,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[_TILE_M, 1, pairs]),
    )


def _operands(m: int, k: int = 256, n: int = 128, panel: int = 64) -> tuple:
    torch.manual_seed(0)
    a = torch.randn(m, k, dtype=torch.bfloat16)
    b = torch.randn(k, n, dtype=torch.bfloat16)
    a3 = a.view(m, k // 2, 2)
    b4 = b.view(k // 2, 2, n // panel, panel).permute(2, 0, 3, 1).contiguous()
    return a, b, a3, b4


def _after(module: ir.Module, stage: str) -> str:
    found = lower_opt_with_amx(module, "_rows_gemm", lambda s, _m: stage in s)
    assert found is not None, f"no stage {stage}"
    return str(found[1])


def _contract_rows(text: str) -> list[int]:
    """The rows of each ``linalg.contract``'s first operand."""
    return [
        int(rows)
        for rows in re.findall(r"linalg\.contract .*?ins\([^:]*: tensor<(\d+)x", text)
    ]


def _module(m: int, static: bool) -> ir.Module:
    _, _, a3, b4 = _operands(m)
    return generate_mlir(_kernel(static, int(a3.shape[1])), [a3, b4])


def test_partial_runtime_tile_pads_one_amx_block() -> None:
    """Runtime rows: the partial tile's contractions are tiled by 16 rows, and no
    contraction multiplies a guard's zeros; the whole tile keeps its register tiles."""
    text = _after(_module(100, static=False), "split_padded_contractions")
    rows = _contract_rows(text)
    assert 16 in rows, rows
    assert 32 in rows, rows  # the whole tile's branch
    generated = set(re.findall(r"(%generated\w*) = tensor\.generate", text))
    for name in generated:
        assert not re.search(rf"linalg\.contract [^\n]*ins\({name}\b", text), name


def test_static_ragged_rows() -> None:
    """Static rows with a ragged last tile (100 of 64-row tiles): the partial
    tile is split into AMX blocks as runtime rows are."""
    text = _after(_module(100, static=True), "split_padded_contractions")
    rows = _contract_rows(text)
    assert 16 in rows, rows
    assert 32 in rows, rows  # the whole tile's branch


def test_without_amx_nothing_is_split() -> None:
    with TargetInfo.override(features=amx_features(False)):
        found = lower_opt_with_amx(
            _module(100, static=False),
            "_rows_gemm",
            lambda s, _m: "split_padded_contractions" in s,
            amx=False,
        )
    assert found is not None
    assert 16 not in _contract_rows(str(found[1]))


# --- the ops on hand-written IR --------------------------------------------------------

_MAPS = """#a = affine_map<(m, n, k) -> (m, k)>
#b = affine_map<(m, n, k) -> (k, n)>
#c = affine_map<(m, n, k) -> (m, n)>"""


def _guarded(
    value: str = "0.0", pad_dim: int = 0, guarded: bool = True, amount: str = "%h"
) -> str:
    """A contraction of a pad guard's zeros (tiling's form), the pad along
    ``pad_dim`` of the 16x32 left operand by ``amount``."""
    high = f"[{amount}, 0]" if pad_dim == 0 else f"[0, {amount}]"
    zeros = """%g = tensor.generate {
      ^bb0(%i: index, %j: index):
        tensor.yield %v : bf16
      } : tensor<16x32xbf16>"""
    if guarded:
        lhs = f"""%l = scf.if %empty -> (tensor<16x16xf32>) {{
      {zeros}
      %r = linalg.contract indexing_maps = [#a, #b, #c] ins(%g, %b : tensor<16x32xbf16>, tensor<32x16xbf16>) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %r : tensor<16x16xf32>
    }} else {{
      %p = tensor.pad %s low[0, 0] high{high} {{
      ^bb0(%i: index, %j: index):
        tensor.yield %z : bf16
      }} : tensor<?x?xbf16> to tensor<16x32xbf16>
      %r = linalg.contract indexing_maps = [#a, #b, #c] ins(%p, %b : tensor<16x32xbf16>, tensor<32x16xbf16>) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>
      scf.yield %r : tensor<16x16xf32>
    }}"""
    else:
        lhs = f"""{zeros}
    %l = linalg.contract indexing_maps = [#a, #b, #c] ins(%g, %b : tensor<16x32xbf16>, tensor<32x16xbf16>) outs(%acc : tensor<16x16xf32>) -> tensor<16x16xf32>"""
    return f"""{_MAPS}
func.func @f(%s: tensor<?x?xbf16>, %b: tensor<32x16xbf16>, %acc: tensor<16x16xf32>, %empty: i1, %h: index) -> tensor<16x16xf32> {{
    %z = arith.constant 0.0 : bf16
    %v = arith.constant {value} : bf16
    %c3 = arith.constant 3 : index
    {lhs}
    return %l : tensor<16x16xf32>
}}"""


def _apply(build, source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        HelionTransformDialect.load()
        module = ir.Module.parse(source)
        with schedule_boilerplate() as (schedule, named_seq):
            build(lh_transform.match_op(named_seq.bodyTarget, "func.func"))
            transform.yield_()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _parsed(source: str) -> str:
    with ir.Context():
        return str(ir.Module.parse(source))


def test_contraction_of_padded_rows_is_skipped() -> None:
    out = _apply(skip_padding_contractions, _guarded())
    assert out.count("linalg.contract") == 1  # the pad's branch only
    assert "scf.yield %arg2" in out  # the guard's branch yields the accumulator


@pytest.mark.parametrize(
    "source",
    [
        _guarded(value="1.0"),  # not zeros
        _guarded(pad_dim=1),  # padding of K: real result elements
        _guarded(guarded=False),  # zeros not from a pad's guard
    ],
    ids=["ones", "padded-k", "unguarded"],
)
def test_other_contractions_stay(source: str) -> None:
    assert _apply(skip_padding_contractions, source) == _parsed(source)


def test_static_pad_amount_is_skipped() -> None:
    """A guard of a pad by a constant amount is skipped as one by a runtime
    amount."""
    out = _apply(skip_padding_contractions, _guarded(amount="%c3"))
    assert out.count("linalg.contract") == 1  # the pad's branch only


def _padded(
    high: str = "%h, 0, 0",
    low: str = "0, 0, 0",
    rows: int = 64,
    versioned: bool = True,
    attrs: str = "",
    grid: str = "",
    value: str = "%z",
    pad_body: str = "",
) -> str:
    """A contraction of a ``rows``-row left operand padded by ``high`` (``low``)
    with ``value`` (``pad_body`` defines ops in the pad's body first). ``grid``:
    in the tile of an ``scf.forall`` over (m, n): ``m`` in the partial version of
    the m dim's full/partial ``scf.if`` (as ``_lower_tile`` versions it), ``nm``
    in the full version of n's and the partial one of m's nested in it, ``user``
    in an ``scf.if`` on an argument; else ``versioned`` an ``scf.if`` on an
    argument without a grid."""
    acc = f"tensor<{rows}x64xf32>"
    lhs = f"tensor<{rows}x16x2xbf16>"
    contract = (
        f"linalg.contract indexing_maps = [#a, #b, #c] {attrs} ins(%p, %b : {lhs}, "
        f"tensor<16x64x2xbf16>) outs(%acc : {acc}) -> {acc}"
    )
    pad = f"""%p = tensor.pad %s low[{low}] high[{high}] {{
      ^bb0(%i: index, %j: index, %k: index):
        {pad_body}
        tensor.yield {value} : bf16
      }} : tensor<?x16x2xbf16> to {lhs}"""
    partial = f"""{pad}
        %q = {contract.replace("outs(%acc", "outs(%o")}
        scf.yield %q : {acc}"""
    if grid:
        if grid == "m":
            tile = f"""%v = scf.if %fm -> ({acc}) {{
        scf.yield %o : {acc}
      }} else {{
        {partial}
      }}"""
        elif grid == "nm":
            tile = f"""%v = scf.if %fn -> ({acc}) {{
        %w = scf.if %fm -> ({acc}) {{
          scf.yield %o : {acc}
        }} else {{
          {partial}
        }}
        scf.yield %w : {acc}
      }} else {{
        scf.yield %o : {acc}
      }}"""
        else:
            tile = f"""%v = scf.if %full -> ({acc}) {{
        scf.yield %o : {acc}
      }} else {{
        {partial}
      }}"""
        body = f"""%r = scf.forall (%t, %u) in (2, 2) shared_outs(%o = %acc) -> ({acc}) {{
      %cm = arith.constant {rows} : index
      %cn = arith.constant 64 : index
      %sm = affine.min affine_map<(d0)[s0] -> ({rows}, s0 - d0 * {rows})>(%t)[%n]
      %sn = affine.min affine_map<(d0)[s0] -> (64, s0 - d0 * 64)>(%u)[%n]
      %fm = arith.cmpi eq, %sm, %cm : index
      %fn = arith.cmpi eq, %sn, %cn : index
      {tile}
      scf.forall.in_parallel {{
        tensor.parallel_insert_slice %v into %o[0, 0] [{rows}, 64] [1, 1] : {acc} into {acc}
      }}
    }}"""
    elif versioned:
        body = f"""%r = scf.if %full -> ({acc}) {{
      %w = tensor.cast %s : tensor<?x16x2xbf16> to {lhs}
      %f = {contract.replace("ins(%p", "ins(%w")}
      scf.yield %f : {acc}
    }} else {{
      {pad}
      %q = {contract}
      scf.yield %q : {acc}
    }}"""
    else:
        body = f"""{pad}
    %r = {contract}"""
    return f"""#a = affine_map<(m, n, k, p) -> (m, k, p)>
#b = affine_map<(m, n, k, p) -> (k, n, p)>
#c = affine_map<(m, n, k, p) -> (m, n)>
func.func @f(%s: tensor<?x16x2xbf16>, %b: tensor<16x64x2xbf16>, %acc: {acc}, %h: index, %full: i1, %n: index) -> {acc} {{
    %z = arith.constant 0.0 : bf16
    %one = arith.constant 1.0 : bf16
    %c3 = arith.constant 3 : index
    {body}
    return %r : {acc}
}}"""


def _split(source: str, amx: bool = True) -> str:
    with TargetInfo.override(features=amx_features(amx)):
        return _apply(split_padded_contractions, source)


def test_edge_tile_split_into_amx_blocks() -> None:
    """A 32-row edge tile: two 16-row blocks, each past the source's end yielding
    its accumulator rows, of whole source rows reading them in place, else
    padding its own rows."""
    out = _split(_padded(grid="m", rows=32))
    assert _contract_rows(out) == [16, 16, 16, 16]
    assert out.count("scf.if") == 5  # the grid tile's and four of the blocks
    assert out.count("tensor.pad") == 3  # the edge pad (dead) and one per block


def test_edge_tile_split_under_a_chain_of_versions() -> None:
    """Grid order (n, m): the m dim's partial version nested in n's full one is
    split too."""
    out = _split(_padded(grid="nm", rows=32))
    assert _contract_rows(out) == [16, 16, 16, 16]


def test_pad_value_defined_in_the_pad_body() -> None:
    """A zero defined inside the pad's body: the blocks' pads yield a zero of
    their own (the body's value does not dominate them)."""
    source = _padded(
        grid="m", rows=32, value="%zz", pad_body="%zz = arith.constant 0.0 : bf16"
    )
    assert _contract_rows(_split(source)) == [16, 16, 16, 16]


def test_rhs_padded_along_n_is_split() -> None:
    """B padded by runtime columns along a result dim: split into 16-column
    blocks of that dim."""
    source = """#a = affine_map<(m, n, k, p) -> (m, k, p)>
#b = affine_map<(m, n, k, p) -> (k, n, p)>
#c = affine_map<(m, n, k, p) -> (m, n)>
func.func @f(%a: tensor<32x16x2xbf16>, %s: tensor<16x?x2xbf16>, %acc: tensor<32x32xf32>, %h: index, %n: index) -> tensor<32x32xf32> {
    %z = arith.constant 0.0 : bf16
    %r = scf.forall (%t) in (2) shared_outs(%o = %acc) -> (tensor<32x32xf32>) {
      %c32 = arith.constant 32 : index
      %sm = affine.min affine_map<(d0)[s0] -> (32, s0 - d0 * 32)>(%t)[%n]
      %fm = arith.cmpi eq, %sm, %c32 : index
      %v = scf.if %fm -> (tensor<32x32xf32>) {
        scf.yield %o : tensor<32x32xf32>
      } else {
        %p = tensor.pad %s low[0, 0, 0] high[0, %h, 0] {
        ^bb0(%i: index, %j: index, %k: index):
          tensor.yield %z : bf16
        } : tensor<16x?x2xbf16> to tensor<16x32x2xbf16>
        %q = linalg.contract indexing_maps = [#a, #b, #c] ins(%a, %p : tensor<32x16x2xbf16>, tensor<16x32x2xbf16>) outs(%o : tensor<32x32xf32>) -> tensor<32x32xf32>
        scf.yield %q : tensor<32x32xf32>
      }
      scf.forall.in_parallel {
        tensor.parallel_insert_slice %v into %o[0, 0] [32, 32] [1, 1] : tensor<32x32xf32> into tensor<32x32xf32>
      }
    }
    return %r : tensor<32x32xf32>
}"""
    out = _split(source)
    assert out.count("linalg.contract") == 4  # two blocks, in place or padded
    assert re.findall(r"tensor<16x16x2xbf16>\) outs", out)


@pytest.mark.parametrize(
    ("source", "amx"),
    [
        (_padded(grid="m", rows=16), True),  # one block already
        (_padded(grid="m", low="1, 0, 0"), True),  # low padding
        (_padded(grid="m", high="0, %h, 0"), True),  # padding of K
        (_padded(grid="m", high="%h, %h, 0"), True),  # two padded dims
        (_padded(grid="m", attrs="{helion.amx_off}"), True),  # off AMX
        (_padded(grid="m"), False),  # no AMX
        (_padded(grid="m", value="%one"), True),  # not a zero pad
        (_padded(grid="m", rows=40), True),  # not whole AMX blocks
        (_padded(grid="user"), True),  # an if of the user's, not a version
        (_padded(versioned=False, rows=32), True),  # not in a grid's partial tile
        (_padded(rows=32), True),  # an if, not a grid's
    ],
    ids=[
        "one-block",
        "low",
        "padded-k",
        "two-dims",
        "amx-off",
        "no-amx",
        "nonzero",
        "rows-40",
        "user-if",
        "no-grid",
        "no-forall",
    ],
)
def test_other_contractions_not_split(source: str, amx: bool) -> None:
    assert _split(source, amx=amx) == _parsed(source)


def test_static_pad_amount_is_split() -> None:
    """A pad by an amount of the grid index and constants only (a static grid's
    ragged tile) is split as one by a runtime amount."""
    source = _padded(grid="m", rows=32, high="%hs, 0, 0").replace(
        "%fm = arith.cmpi",
        "%hs = affine.apply affine_map<(d0) -> (d0 + 3)>(%t)\n      %fm = arith.cmpi",
    )
    assert _contract_rows(_split(source)) == [16, 16, 16, 16]


def _colsum(a: Tensor, b: Tensor) -> Tensor:
    """(a @ b).sum(0): an inner tile loop over the runtime rows, unversioned."""
    m, k = a.shape
    n = b.shape[1]
    hl.specialize(k)
    hl.specialize(n)
    out = torch.empty([n], dtype=torch.float32, device=a.device)
    for tile_n in hl.tile(n):
        tot = hl.zeros([tile_n], dtype=torch.float32)
        for tile_m in hl.tile(m):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = acc + torch.matmul(a[tile_m, tile_k], b[tile_k, tile_n])
            tot = tot + acc.sum(0)
        out[tile_n] = tot
    return out


def test_inner_runtime_loop_keeps_register_tiles() -> None:
    """An inner tile loop over runtime rows is not versioned full/partial: its
    register tiles keep lighthouse's 32 rows and its edge tile is not split (the
    split edge's code would run in every one of its tiles)."""
    kernel = helion.kernel(
        _colsum,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=[64, 64, 256]),
    )
    a = torch.randn(4096, 2048, dtype=torch.bfloat16)
    b = torch.randn(2048, 4096, dtype=torch.bfloat16)
    found = lower_opt_with_amx(
        generate_mlir(kernel, [a, b]),
        "_colsum",
        lambda s, _m: "split_padded_contractions" in s,
    )
    assert found is not None
    rows = _contract_rows(str(found[1]))
    assert rows and 16 not in rows, rows


# --- execution -----------------------------------------------------------------------


@amx_host_only
@pytest.mark.parametrize("m", [1, 16, 17, 40, 48, 64, 100, 129])
def test_ragged_rows_match_whole_tiles(m: int) -> None:
    """Rows of a partial tile give the same bits as the same rows in whole tiles
    (zero rows appended), and match an f32 product within bf16 rounding."""
    a, b, a3, b4 = _operands(m)
    kernel = _kernel(False, int(a3.shape[1]))
    out = kernel(a3, b4).reshape(m, -1)
    whole = -(-m // _TILE_M) * _TILE_M
    padded = torch.zeros(whole, a3.shape[1], 2, dtype=a3.dtype)
    padded[:m] = a3
    ref = kernel(padded, b4).reshape(whole, -1)[:m]
    assert torch.equal(out, ref)
    exact = (a.float() @ b.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, exact, atol=0.1, rtol=1.6e-2)


def _before_unmapped(tensor: Tensor, keep: list[object]) -> Tensor:
    """A copy of ``tensor`` that ends where 4 MiB of pages without any access begin,
    so a read past its end faults at once. ``keep`` holds the mapping."""
    size = tensor.numel() * tensor.element_size()
    guard = 4 << 20
    total = -(-size // mmap.PAGESIZE) * mmap.PAGESIZE + guard
    buffer = mmap.mmap(-1, total)
    start = ctypes.addressof(ctypes.c_char.from_buffer(buffer))
    libc = ctypes.CDLL(None)
    assert libc.mprotect(ctypes.c_void_p(start + total - guard), guard, 0) == 0
    keep.append(buffer)
    copy = torch.frombuffer(
        buffer, dtype=torch.uint8, count=size, offset=total - guard - size
    )
    return copy.view(tensor.dtype).view(tensor.shape).copy_(tensor)


@amx_host_only
@pytest.mark.isolated
@pytest.mark.parametrize(
    ("m", "k", "n"),
    # The edge block of 100 rows starts 4 rows before their end; also the sizes of
    # a model's linear that read past its rows.
    [(100, 256, 128), (36, 256, 128), (4, 256, 128), (100, 8192, 2048)],
)
def test_ragged_rows_read_nothing_past_them(m: int, k: int, n: int) -> None:
    """Regression: the rows of a partial tile's edge block were sliced with a size that
    is negative where the block lies past the rows; loop-invariant code motion moved that
    slice out of its guard, and its copy read past the rows (a fault when the next page
    is unmapped)."""
    a, b, a3, b4 = _operands(m, k, n)
    kernel = _kernel(False, int(a3.shape[1]))
    keep: list[object] = []
    out = kernel(_before_unmapped(a3, keep), b4).reshape(m, -1)
    assert torch.equal(out, kernel(a3.clone(), b4).reshape(m, -1))
