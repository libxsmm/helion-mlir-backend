"""Loads and stores at positions read from a tensor, ``out[idx[t]] = v[t]``: one store
per lane in order within a loop's iteration, and the iterations of loops inside the
grid in order; the top-level grid's iterations have no order (Helion's rule), so what
two of them store at one position isn't tested. Only real lanes whose mask holds
store. Outside of the dim a store is
skipped and a load takes the nearest element, as in Helion's reference mode."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from unittest import mock

import helion
import helion.language as hl
import pytest
import torch

from tests.harness import assert_as_reference

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError
from helion_mlir_backend._compiler.targets import CpuTarget

if TYPE_CHECKING:
    from collections.abc import Callable


def kernel(*blocks: int, static: bool = True) -> Callable[[object], helion.Kernel]:
    return helion.kernel(
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


def stored(
    out: torch.Tensor,
    idx: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """``out[idx] = value`` lane by lane, where ``mask`` holds."""
    out = out.clone()
    for lane, at in enumerate(idx.tolist()):
        row = out[at].clone()
        keep = torch.ones_like(row, dtype=torch.bool) if mask is None else mask[lane]
        out[at] = torch.where(keep, value[lane].to(out.dtype), row)
    return out


@kernel(8)
def put(idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(idx.size(0)):
        out[idx[t]] = v[t]
    return out


@kernel(8, 16)
def put_rows(idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tb, tc in hl.tile(v.shape):
        out[idx[tb], tc] = v[tb, tc]
    return out


@kernel(1, 8)
def put_in_row(idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tb, tc in hl.tile(v.shape):
        out[tb.begin, idx[tb.begin, tc]] = v[tb.begin, tc]
    return out


@kernel(8)
def put_in_grid_row(
    idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for r in hl.grid(v.size(0)):
        for t in hl.tile(v.size(1)):
            out[r, idx[r, t]] = v[r, t]
    return out


@kernel(8)
def add_at(idx: torch.Tensor, v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(idx.size(0)):
        x[idx[t]] = x[idx[t]] + v[t]
    return x


@kernel(8)
def add_at_inside(idx: torch.Tensor, v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """``add_at`` in a loop inside a grid of one iteration: its tiles in order."""
    for _ in hl.grid(1):
        for t in hl.tile(idx.size(0)):
            x[idx[t]] = x[idx[t]] + v[t]
    return x


@kernel(8)
def put_masked(
    idx: torch.Tensor, v: torch.Tensor, m: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for t in hl.tile(idx.size(0)):
        hl.store(out, [idx[t]], v[t], extra_mask=m[t])
    return out


@kernel(8, 16)
def put_rows_masked(
    idx: torch.Tensor, v: torch.Tensor, m: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tb, tc in hl.tile(v.shape):
        hl.store(out, [idx[tb], tc], v[tb, tc], extra_mask=m[tb, tc])
    return out


@kernel(8, 16)
def put_rows_lane_mask(
    idx: torch.Tensor, v: torch.Tensor, m: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tb, tc in hl.tile(v.shape):
        hl.store(out, [idx[tb], tc], v[tb, tc], extra_mask=m[tb][:, None])
    return out


@kernel(8)
def put_shifted(
    idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor, by: hl.constexpr
) -> torch.Tensor:
    for t in hl.tile(idx.size(0)):
        out[idx[t] + by] = v[t]
    return out


@kernel()
def put_scalars(idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for r in hl.grid(idx.size(0)):
        out[idx[r]] = v[r]
    return out


@kernel(16)
def move_rows(
    src: torch.Tensor, dst: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Both rows are scalars read from a tensor."""
    for r in hl.grid(src.size(0)):
        for t in hl.tile(x.size(1)):
            out[dst[r], t] = x[src[r], t]
    return out


# --- one lane after the other -------------------------------------------------------


@pytest.mark.parametrize("lanes", [8, 20, 3])
@pytest.mark.parametrize("pipeline", ["opt", "scalar"])
def test_store_at_distinct_positions(lanes: int, pipeline: str) -> None:
    """Whole tiles, a partial last one, and less than a tile."""
    idx, v = torch.randperm(40)[:lanes], torch.randn(lanes)
    out = torch.randn(40)
    expected = stored(out, idx, v)
    config = helion.Config(block_sizes=[8], mlir_pipeline=pipeline)
    fn = helion.kernel(put.fn, backend="mlir", static_shapes=True, config=config)
    assert fn(idx, v, out) is out
    assert torch.equal(out, expected)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize(
    "dtype",
    [torch.float32, torch.bfloat16, torch.int32, torch.int64, torch.int8, torch.bool],
)
def test_dtypes(dtype: torch.dtype, index_dtype: torch.dtype) -> None:
    idx = torch.randperm(40)[:20].to(index_dtype)
    v = torch.randint(0, 2 if dtype == torch.bool else 100, (20,)).to(dtype)
    out = torch.zeros(40, dtype=dtype)
    assert torch.equal(put(idx, v, out), stored(torch.zeros_like(out), idx, v))


def test_value_takes_the_destinations_dtype() -> None:
    idx, v = torch.randperm(40)[:20], torch.randn(20) * 50
    out = torch.zeros(40, dtype=torch.int32)
    assert torch.equal(put(idx, v, out), stored(torch.zeros_like(out), idx, v))


@pytest.mark.parametrize("shape", [(16, 32), (20, 37), (3, 5)])
def test_store_rows(shape: tuple[int, int]) -> None:
    idx, v = torch.randperm(40)[: shape[0]], torch.randn(shape)
    out = torch.randn(40, shape[1])
    expected = stored(out, idx, v)
    assert torch.equal(put_rows(idx, v, out), expected)


def test_store_in_rows() -> None:
    idx = torch.stack([torch.randperm(40)[:20] for _ in range(70)])
    v, out = torch.randn(70, 20), torch.randn(70, 40)
    expected = out.scatter(1, idx, v)
    assert torch.equal(put_in_row(idx, v, out), expected)


def test_last_of_repeated_positions_stays() -> None:
    """Repeated within a tile (one iteration); the tiles' positions don't meet."""
    idx = torch.arange(60) // 8 * 5 + torch.randint(0, 3, (60,))
    v = torch.arange(60.0)
    out = torch.full((40,), -1.0)
    assert torch.equal(put(idx, v, out.clone()), stored(out, idx, v))
    rows = v[:, None].expand(60, 37).clone()
    wide = torch.full((40, 37), -1.0)
    assert torch.equal(put_rows(idx, rows, wide.clone()), stored(wide, idx, rows))


def test_read_modify_write() -> None:
    idx, v, x = torch.randperm(40)[:20], torch.randn(20), torch.randn(40)
    expected = x.index_add(0, idx, v)
    assert torch.equal(add_at(idx, v, x), expected)


def test_read_modify_write_of_a_repeated_position() -> None:
    """A tile reads before it stores: one of its values is added, not their sum. The
    next tile of the loop inside reads what this one stored."""
    idx = torch.tensor([5] * 8 + [5] * 4)
    v = 2.0 ** torch.arange(12)
    x = torch.zeros(40)
    add_at_inside(idx, v, x)
    assert x[5] == v[7] + v[11]


# --- what doesn't store ---------------------------------------------------------------


def test_masked_lanes_dont_store() -> None:
    """Wherever they point."""
    idx, v = torch.randperm(40)[:20], torch.randn(20)
    mask = torch.arange(20) % 3 != 1
    idx[~mask] = torch.tensor([1000, -1000, 40, -41, 1 << 50, 0, 7])
    base = torch.randn(60)
    out = base[10:50]
    kept = base.clone()
    expected = out.clone()
    expected[idx[mask]] = v[mask]
    put_masked(idx, v, mask, out)
    assert torch.equal(out, expected)
    assert torch.equal(base[:10], kept[:10])
    assert torch.equal(base[50:], kept[50:])


def test_no_lane_stores() -> None:
    idx, out = torch.full((20,), 99), torch.randn(40)
    expected = out.clone()
    put_masked(idx, torch.randn(20), torch.zeros(20, dtype=torch.bool), out)
    assert torch.equal(out, expected)


def test_elementwise_mask_of_rows() -> None:
    idx, v = torch.randperm(40)[:20], torch.randn(20, 37)
    mask = torch.rand(20, 37) > 0.4
    mask[7] = False
    idx[7] = 1000
    out = torch.randn(40, 37)
    reachable = idx.clone()
    reachable[7] = 0
    expected = stored(out, reachable, v, mask)
    assert torch.equal(put_rows_masked(idx, v, mask, out), expected)


def test_masked_off_elements_of_another_iteration_stay() -> None:
    """Lanes 3 (first tile) and 15 (second tile) store into one row, on the even and
    the odd columns: each tile's masked-off elements are the other's (valid Helion,
    as each element is stored once). Neither may undo the other's."""
    idx, v = torch.randperm(40)[:20], torch.randn(20, 37)
    idx[15] = idx[3]
    mask = torch.rand(20, 37) > 0.4
    mask[3] = torch.arange(37) % 2 == 0
    mask[15] = ~mask[3]
    out = torch.randn(40, 37)
    expected = stored(out, idx, v, mask)
    # A masked store writes the old values back where the mask is off: the grid stays
    # in order (races show only some of the time, so the order is what's checked).
    assert "scf.forall" not in str(generate_mlir(put_rows_masked, [idx, v, mask, out]))
    for _ in range(20):
        assert torch.equal(put_rows_masked(idx, v, mask, out.clone()), expected)


def test_lane_mask_of_rows() -> None:
    idx, v = torch.randperm(40)[:20], torch.randn(20, 37)
    mask = torch.arange(20) % 2 == 0
    out = torch.randn(40, 37)
    expected = stored(out, idx, v, mask[:, None].expand(20, 37))
    assert torch.equal(put_rows_lane_mask(idx, v, mask, out), expected)


@pytest.mark.parametrize("by", [5, -3])
def test_padding_of_a_partial_tile_doesnt_store(by: int) -> None:
    """Its index is computed from zeros: 5 or -3, both in bounds."""
    idx = torch.randperm(30)[:20] + 5
    v, out = torch.randn(20), torch.randn(40)
    expected = stored(out, idx + by, v)
    assert torch.equal(put_shifted(idx, v, out, hl.constexpr(by)), expected)


def put_lanes(x: torch.Tensor, at: torch.Tensor, out: torch.Tensor) -> None:
    """Each row's 32 lanes from its own position: a tile of 32 rows has as many."""
    hl.specialize(x.size(1))
    for rows in hl.tile(x.size(0)):
        for r in hl.grid(rows.begin, rows.end):
            out[at[r] + hl.arange(32)] = x[r, :]


def put_after_largest(at: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    """32 lanes after the largest position of a tile, which may be partial."""
    for t in hl.tile(at.size(0)):
        out[at[t].amax(0) + hl.arange(32)] = v[t].sum(0)


def put_flat(idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    for r, c in hl.tile(idx.shape):
        out[idx[r, c].reshape(-1)] = v[r, c].reshape(-1)


@pytest.mark.parametrize("rows", [16, 32, 64])
def test_lanes_of_a_number_beside_a_partial_tile(rows: int) -> None:
    """Their lanes are all real, also when the tile has as many rows."""
    fn = kernel(rows, static=False)(put_lanes)
    at = torch.randperm(7)[:5] * 32
    assert_as_reference(fn, torch.randn(5, 32), at, torch.randn(224))


@pytest.mark.parametrize("lanes", [16, 32, 64])
def test_lanes_of_a_number_from_a_reduced_partial_tile(lanes: int) -> None:
    fn = kernel(lanes, static=False)(put_after_largest)
    at = torch.tensor([64, 0, 32])
    assert_as_reference(fn, at, torch.randn(3), torch.randn(128))


def test_index_reshaped_from_a_partial_tile_is_refused() -> None:
    fn = kernel(4, 8, static=False)(put_flat)
    idx = torch.randperm(60).reshape(6, 10)
    with pytest.raises(UnsupportedOperationError, match="reshaped from a partial tile"):
        generate_mlir(fn, [idx, torch.randn(6, 10), torch.randn(60)])


# --- positions outside of the dim -----------------------------------------------------


@kernel(8)
def take(idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), dtype=x.dtype)
    for t in hl.tile(idx.size(0)):
        out[t] = x[idx[t]]
    return out


@kernel(8)
def take_rows(idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), x.size(1), dtype=x.dtype)
    for t in hl.tile(idx.size(0)):
        out[t, :] = x[idx[t], :]
    return out


@kernel(8)
def take_columns(idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), idx.size(0), dtype=x.dtype)
    for t in hl.tile(idx.size(0)):
        out[:, t] = x[:, idx[t]]
    return out


@kernel(8)
def take_in_row(idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), idx.size(0), dtype=x.dtype)
    for r in hl.grid(x.size(0)):
        for t in hl.tile(idx.size(0)):
            out[r, t] = x[r, idx[t]]
    return out


@kernel(8)
def take_masked(idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """The mask keeps some of the positions outside."""
    out = torch.empty(idx.size(0), dtype=x.dtype)
    for t in hl.tile(idx.size(0)):
        out[t] = hl.load(x, [idx[t]], extra_mask=idx[t] > 5)
    return out


@kernel()
def take_scalars(idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), dtype=x.dtype)
    for r in hl.grid(idx.size(0)):
        out[r] = x[idx[r]]
    return out


@kernel()
def take_labels(idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(x.size(0), dtype=x.dtype)
    for r in hl.grid(x.size(0)):
        out[r] = x[r, idx[r]]
    return out


@kernel(16)
def take_scalar_rows(idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = torch.empty(idx.size(0), x.size(1), dtype=x.dtype)
    for r in hl.grid(idx.size(0)):
        for t in hl.tile(x.size(1)):
            out[r, t] = x[idx[r], t]
    return out


FAR = (40, -1, -40, -41, 47, 1 << 40, -(1 << 63), (1 << 63) - 1)


def _positions(dtype: torch.dtype = torch.int64) -> torch.Tensor:
    """21 positions of a dim of 40, 8 of them outside. The reference mode stores what is
    at the nearest position there, so no other lane stores at the first or last one."""
    idx = torch.randperm(38)[:21] + 1
    far = torch.tensor(FAR).clamp(torch.iinfo(dtype).min, torch.iinfo(dtype).max)
    idx[torch.randperm(21)[: len(FAR)]] = far
    return idx.to(dtype)


ELEMENTS = (take, take_masked, take_scalars)
ROWS = (take_rows, take_scalar_rows)
COLUMNS = (take_columns, take_in_row)


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize(
    "fn", [*ELEMENTS, *ROWS, *COLUMNS, take_labels], ids=lambda fn: fn.name
)
def test_loads_outside(fn: helion.Kernel, static: bool) -> None:
    idx = _positions()
    shape = (40, 19) if fn in ROWS else (40,) if fn in ELEMENTS else (21, 40)
    blocks = fn.configs[0].block_sizes
    assert_as_reference(kernel(*blocks, static=static)(fn.fn), idx, torch.randn(shape))


@pytest.mark.parametrize("static", [True, False])
@pytest.mark.parametrize(
    "fn", [put, put_rows, put_in_grid_row, put_scalars, add_at], ids=lambda fn: fn.name
)
def test_stores_outside_are_skipped(fn: helion.Kernel, static: bool) -> None:
    idx, v, out = _positions(), torch.randn(21), torch.randn(40)
    if fn is put_rows:
        v, out = torch.randn(21, 19), torch.randn(40, 19)
    elif fn is put_in_grid_row:
        idx = torch.stack([_positions() for _ in range(5)])
        v, out = torch.randn(5, 21), torch.randn(5, 40)
    blocks = fn.configs[0].block_sizes
    assert_as_reference(kernel(*blocks, static=static)(fn.fn), idx, v, out)


@pytest.mark.parametrize("dtype", [torch.int8, torch.int16, torch.int32])
def test_narrow_positions_outside(dtype: torch.dtype) -> None:
    idx = _positions(dtype)
    # The reference mode takes neither as an index.
    wide = idx.long()
    x, v, out = torch.randn(40), torch.randn(21), torch.randn(40)
    assert torch.equal(take(idx, x), x[wide.clamp(0, 39)])
    inside = (wide >= 0) & (wide < 40)
    expected = stored(out, wide[inside], v[inside])
    assert torch.equal(put(idx, v, out), expected)


def test_positions_outside_by_the_mask_or_not() -> None:
    idx, v, out = _positions(), torch.randn(21), torch.randn(40)
    assert_as_reference(put_masked, idx, v, torch.arange(21) % 3 != 0, out)


def test_rows_from_and_to_outside() -> None:
    src, dst = _positions(), _positions()
    assert_as_reference(move_rows, src, dst, torch.randn(40, 37), torch.randn(40, 37))


def test_everything_outside() -> None:
    idx = torch.arange(40, 61)
    assert_as_reference(put, idx, torch.randn(21), torch.randn(40))
    assert_as_reference(take, idx, torch.randn(40))


@pytest.mark.parametrize("static", [True, False])
def test_an_empty_dim(static: bool) -> None:
    """Every position is outside of it."""
    idx, v = torch.tensor([0, -1, 5, 1 << 40]), torch.ones(4, 5)
    for fn, args in (
        (put, [v[:, 0], torch.zeros(0)]),
        (put_scalars, [v[:, 0], torch.zeros(0)]),
        (put_rows, [v, torch.zeros(0, 5)]),
        (take, [torch.zeros(0)]),
        (take_scalars, [torch.zeros(0)]),
        (take_rows, [torch.zeros(0, 5)]),
    ):
        same = kernel(*fn.configs[0].block_sizes, static=static)(fn.fn)
        assert not same(idx, *args).any(), fn.name


def test_non_contiguous_destination() -> None:
    idx, v = torch.randperm(40)[:20], torch.randn(20)
    base = torch.randn(40, 3)
    expected = base.clone()
    expected[:, 1] = stored(base[:, 1], idx, v)
    put(idx, v, base[:, 1])
    assert torch.equal(base, expected)


# --- scalars read from a tensor ---------------------------------------------------------


def test_scalar_positions() -> None:
    idx, v, out = torch.randperm(40)[:20], torch.randn(20), torch.randn(40)
    expected = stored(out, idx, v)
    assert torch.equal(put_scalars(idx, v, out), expected)


def test_scalar_rows() -> None:
    src, dst = torch.randint(0, 9, (20,)), torch.randperm(40)[:20]
    x, out = torch.randn(9, 37), torch.randn(40, 37)
    expected = stored(out, dst, x[src])
    assert torch.equal(move_rows(src, dst, x, out), expected)


# --- values read before a store to the same tensor ------------------------------------------


@kernel(8)
def keep_old(
    idx: torch.Tensor, v: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> None:
    """A loop inside a grid of one iteration: its tiles in order."""
    for _ in hl.grid(1):
        for t in hl.tile(idx.size(0)):
            tile = x[t]
            lanes = x[idx[t]]
            x[idx[t]] = v[t]
            out[0, t] = tile
            out[1, t] = lanes


@kernel(8)
def swap_at(idx: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> None:
    for t in hl.tile(idx.size(0)):
        a = x[idx[t]]
        b = y[t]
        x[idx[t]] = b
        y[t] = a


@kernel(1, 8)
def swap_in_rows(idx: torch.Tensor, x: torch.Tensor, y: torch.Tensor) -> None:
    """Parallel over the rows, the plain store first."""
    for r, t in hl.tile(idx.shape):
        a = x[r.begin, idx[r.begin, t]]
        b = y[r.begin, t]
        y[r.begin, t] = a
        x[r.begin, idx[r.begin, t]] = b


@kernel(8)
def swap_rows(i: torch.Tensor, j: torch.Tensor, x: torch.Tensor) -> None:
    for r in hl.grid(i.size(0)):
        for t in hl.tile(x.size(1)):
            a = x[i[r], t]
            b = x[j[r], t]
            x[i[r], t] = b
            x[j[r], t] = a


@pytest.mark.parametrize("lanes", [16, 21])
def test_values_read_before_a_store_stay(lanes: int) -> None:
    """Each tile reads what the tiles before it left."""
    idx, v, x = torch.randperm(lanes), torch.randn(lanes), torch.randn(lanes)
    out = torch.empty(2, lanes)
    expected, kept = x.clone(), torch.empty(2, lanes)
    for begin in range(0, lanes, 8):
        tile = slice(begin, min(begin + 8, lanes))
        kept[0, tile] = expected[tile]
        kept[1, tile] = expected[idx[tile]]
        expected[idx[tile]] = v[tile]
    keep_old(idx, v, x, out)
    assert torch.equal(x, expected)
    assert torch.equal(out, kept)


@pytest.mark.parametrize("lanes", [16, 21])
def test_swaps(lanes: int) -> None:
    idx, x, y = torch.randperm(lanes), torch.randn(lanes), torch.randn(lanes)
    old_x, old_y = x.clone(), y.clone()
    swap_at(idx, x, y)
    assert torch.equal(x[idx], old_y)
    assert torch.equal(y, old_x[idx])

    idx = torch.stack([torch.randperm(lanes) for _ in range(70)])
    x, y = torch.randn(70, lanes), torch.randn(70, lanes)
    old_x, old_y = x.clone(), y.clone()
    swap_in_rows(idx, x, y)
    assert torch.equal(x.gather(1, idx), old_y)
    assert torch.equal(y, old_x.gather(1, idx))

    rows = torch.randperm(12)
    x = torch.randn(12, lanes)
    old_x = x.clone()
    swap_rows(rows[:6], rows[6:], x)
    assert torch.equal(x[rows], old_x[rows.roll(6)])


# --- kernels as serving engines run them -------------------------------------------------


@kernel()
def advance(idx: torch.Tensor, starts: torch.Tensor, computed: torch.Tensor) -> None:
    """Each request's count of computed tokens grows by its tokens of this step."""
    for r in hl.grid(idx.size(0)):
        slot = idx[r]
        computed[slot] = computed[slot] + (starts[r + 1] - starts[r])


def test_advance() -> None:
    idx = torch.randperm(256)[:12]
    lengths = torch.randint(0, 300, (12,), dtype=torch.int32)
    starts = torch.cat([torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).int()])
    computed = torch.randint(0, 999, (256,), dtype=torch.int32)
    expected = computed.index_add(0, idx, lengths)
    advance(idx, starts, computed)
    assert torch.equal(computed, expected)


@kernel(4)
def sample_rows(
    idx: torch.Tensor,
    starts: torch.Tensor,
    seq_lens: torch.Tensor,
    prefill: torch.Tensor,
    last: torch.Tensor,
    logit_starts: torch.Tensor,
    most: hl.constexpr,
    input_ids: torch.Tensor,
    rows: torch.Tensor,
) -> None:
    """The token rows to sample from, the last ones of each request, and the last
    sampled token as the input of the requests past their prompt."""
    for r in hl.grid(idx.size(0)):
        slot = idx[r]
        count = logit_starts[r + 1] - logit_starts[r]
        first = starts[r + 1] - count
        for t in hl.tile(most):
            hl.store(
                rows,
                [logit_starts[r] + t.index],
                first + t.index,
                extra_mask=t.index < count,
            )
        generated = seq_lens[r] - count >= prefill[slot]
        hl.store(input_ids, [first], last[slot, 0], extra_mask=generated)


def test_sample_rows() -> None:
    requests, slots = 12, 64
    idx = torch.randperm(slots)[:requests]
    lengths = torch.randint(1, 30, (requests,), dtype=torch.int32)
    counts = torch.minimum(torch.randint(0, 7, (requests,), dtype=torch.int32), lengths)
    zero = torch.zeros(1, dtype=torch.int32)
    starts = torch.cat([zero, lengths.cumsum(0).int()])
    logit_starts = torch.cat([zero, counts.cumsum(0).int()])
    counts_at = logit_starts.tolist()
    seq_lens = lengths + 20
    prefill = torch.randint(15, 45, (slots,), dtype=torch.int32)
    last = torch.randint(0, 1000, (slots, 1))
    ids = torch.full((int(starts[-1]) + 1,), -1, dtype=torch.int32)
    rows = torch.full((counts_at[-1],), -1)
    expected_ids, expected_rows = ids.clone(), rows.clone()
    for r in range(requests):
        first = int(starts[r + 1] - counts[r])
        for j in range(int(counts[r])):
            expected_rows[counts_at[r] + j] = first + j
        if seq_lens[r] - counts[r] >= prefill[idx[r]]:
            expected_ids[first] = last[idx[r], 0]
    most = hl.constexpr(7)
    sample_rows(idx, starts, seq_lens, prefill, last, logit_starts, most, ids, rows)
    assert torch.equal(rows, expected_rows)
    assert torch.equal(ids, expected_ids)


# --- calls ------------------------------------------------------------------------------


@kernel(8)
def follow(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(x.size(0)):
        out[x[t]] = x[t] + 1
    return out


def test_input_sharing_memory_with_the_destination() -> None:
    """The input keeps its values at the call, as for other stores."""
    data = torch.randperm(24)
    expected = stored(data, data, data + 1)
    follow(data, data.view(24))
    assert torch.equal(data, expected)


def test_calls_run_natively() -> None:
    """A kernel that stores at tensor positions is called as any other one."""
    idx, v, out = torch.randperm(40)[:20], torch.randn(20), torch.randn(40)
    fn = kernel(8)(put.fn)
    fn(idx, v, out)
    run = fn.bind((idx, v, out))._run
    before = run.native_calls
    for _ in range(3):
        fn(idx, v, out)
    assert run.native_calls == before + 3


def test_runtime_shapes() -> None:
    dynamic = kernel(8, 16, static=False)(put_rows.fn)
    for lanes, slots in ((20, 40), (5, 7), (20, 90)):
        idx, v = torch.randperm(slots)[:lanes], torch.randn(lanes, 37)
        out = torch.randn(slots, 37)
        expected = stored(out, idx, v)
        assert torch.equal(dynamic(idx, v, out), expected)
        assert torch.equal(dynamic(idx + slots, v, out), expected)


def test_runtime_shape_of_a_read_modify_write() -> None:
    dynamic = kernel(8, static=False)(add_at.fn)
    for lanes, slots in ((20, 40), (5, 7)):
        idx, v, x = (
            torch.randperm(slots)[:lanes],
            torch.randn(lanes),
            torch.randn(slots),
        )
        expected = x.index_add(0, idx, v)
        assert torch.equal(dynamic(idx, v, x), expected)


@kernel(8, static=False)
def add_rows(idx: torch.Tensor, v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(idx.size(0)):
        x[idx[t], :] = x[idx[t], :] + v[t, :]
    return x


def test_runtime_shape_of_a_read_modify_write_of_rows() -> None:
    """Rows of a runtime size, loaded, added to and stored."""
    for lanes, rows in ((20, 40), (5, 7)):
        idx = torch.randperm(rows)[:lanes]
        v, x = torch.randn(lanes, 9), torch.randn(rows, 9)
        expected = x.index_add(0, idx, v)
        assert torch.equal(add_rows(idx, v, x), expected)


# --- the generated code -------------------------------------------------------------------


def test_rows_run_in_parallel() -> None:
    idx, v = torch.zeros(70, 20, dtype=torch.int64), torch.zeros(70, 20)
    text = str(generate_mlir(put_in_row, [idx, v, torch.zeros(70, 40)]))
    assert re.search(r"scf\.forall \(%arg\d+, %arg\d+\) in \(70, 3\)", text)
    # The grid's iterations share ``out`` (Helion's rule: they have no order).
    text = str(generate_mlir(put, [idx[0], v[0], torch.zeros(40)]))
    assert "scf.forall" in text


# --- refused --------------------------------------------------------------------------------


@kernel(8, 8)
def put_two(
    i: torch.Tensor, j: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for a, b in hl.tile(v.shape):
        out[i[a], j[b]] = v[a, b]
    return out


def test_several_index_tensors_are_refused() -> None:
    idx = torch.arange(16)
    with pytest.raises(UnsupportedOperationError, match="several index tensors"):
        generate_mlir(put_two, [idx, idx, torch.randn(16, 16), torch.randn(40, 40)])


@pytest.mark.parametrize("kernel", [take, put])
def test_float_positions_are_refused(kernel: helion.Kernel) -> None:
    idx, v = torch.zeros(20), torch.randn(20)
    args = [idx, v] if kernel is take else [idx, v, torch.zeros(40)]
    with pytest.raises(UnsupportedOperationError, match="signed integers, not torch.f"):
        generate_mlir(kernel, args)


def test_targets_without_loops_over_lanes_refuse_it() -> None:
    args = [torch.arange(20), torch.randn(20), torch.randn(40)]
    with (
        mock.patch.object(CpuTarget, "loops_over_lanes", False),
        pytest.raises(UnsupportedOperationError, match="scatter"),
    ):
        generate_mlir(put, args)
