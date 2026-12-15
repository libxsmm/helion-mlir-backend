"""Which loops of a grid run in parallel: the leading ones whose iterations own what they
store, and those that store at positions read from a tensor (Helion's rule: the
top-level grid's iterations have no order, so they don't store the same elements).
The others run in order, as their iterations may store the same elements. A grid that
runs on one thread says so: it's right but slow, and nothing else shows it."""

from __future__ import annotations

import logging

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir.lowering import loops

LOGGER = loops.__name__


@pytest.fixture(autouse=True)
def _forget(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(loops, "_reported_sequential", set())


def kernel(*blocks: int) -> object:
    return helion.kernel(
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=list(blocks)),
    )


@kernel(16, 1)
def chunk_maxima(x: torch.Tensor, chunks: hl.constexpr) -> torch.Tensor:
    out = torch.empty(x.size(0), chunks, dtype=x.dtype)
    for v, r in hl.tile([x.size(1), x.size(0)]):
        out[r, v.begin // 16] = torch.amax(x[r, v], dim=-1)
    return out


@kernel(1, 16)
def chunk_maxima_by_id(x: torch.Tensor, chunks: hl.constexpr) -> torch.Tensor:
    out = torch.empty(x.size(0), chunks, dtype=x.dtype)
    for r, v in hl.tile(x.shape):
        out[r, v.id] = torch.amax(x[r, v], dim=-1)
    return out


@kernel(8)
def put(idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for t in hl.tile(idx.size(0)):
        out[idx[t]] = v[t]
    return out


@kernel(16)
def read_back(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Read back by an inner grid's index: 'out' isn't owned."""
    for t in hl.tile(x.size(0)):
        out[t] = x[t] * 2
        for r in hl.grid(t.begin, t.end):
            out[r] = out[r] + 1
    return out


@kernel(16)
def read_back_and_put(
    x: torch.Tensor, out: torch.Tensor, place: torch.Tensor, seen: torch.Tensor
) -> torch.Tensor:
    """As ``read_back``, and 'seen' stored at positions read from a tensor."""
    for t in hl.tile(x.size(0)):
        out[t] = x[t] * 2
        for r in hl.grid(t.begin, t.end):
            seen[place[r]] = out[r]
    return out


@kernel(16)
def read_back_by_tiles_and_put(
    x: torch.Tensor, out: torch.Tensor, place: torch.Tensor, seen: torch.Tensor
) -> torch.Tensor:
    """Read back by tiles of one element inside the grid's tile: owned."""
    for t in hl.tile(x.size(0)):
        out[t] = x[t] * 2
        for r in hl.tile(t.begin, t.end, block_size=1):
            seen[place[r]] = out[r]
    return out


# --- the result is that of the loops in order -----------------------------------------


@kernel(4, 8)
def row_sums(x: torch.Tensor, s: torch.Tensor) -> None:
    for r, t in hl.tile(x.shape):
        s[r] = s[r] + x[r, t].sum(1)


@kernel()
def decayed_rows(x: torch.Tensor, s: torch.Tensor) -> None:
    for i, j in hl.grid(x.shape):
        s[i] = s[i] * 0.5 + x[i, j]


@kernel()
def decayed_rows_inside(x: torch.Tensor, s: torch.Tensor) -> None:
    for j, i in hl.grid([x.size(1), x.size(0)]):
        s[i] = s[i] * 0.5 + x[i, j]


@kernel()
def last_column(x: torch.Tensor, s: torch.Tensor) -> None:
    for r, c in hl.grid(x.shape):
        s[r] = x[r, c]


@kernel()
def rows_and_columns(x: torch.Tensor, s: torch.Tensor, c: torch.Tensor) -> None:
    """No loop owns what both tensors get."""
    for i, j in hl.grid(x.shape):
        s[i] = s[i] * 0.5 + x[i, j]
        c[j] = c[j] * 0.5 + x[i, j]


@kernel()
def rows_and_total(x: torch.Tensor, s: torch.Tensor, total: torch.Tensor) -> None:
    for i, j in hl.grid(x.shape):
        s[i] = s[i] + x[i, j]
        total[0] = total[0] * 0.5 + x[i, j]


@kernel()
def down(x: torch.Tensor) -> None:
    """An iteration reads what the one before it in the first dim stored."""
    for i, j in hl.grid([x.size(0) - 1, x.size(1)]):
        x[i + 1, j] = x[i + 1, j] + 0.5 * x[i, j]


@kernel()
def across(x: torch.Tensor) -> None:
    for i, j in hl.grid([x.size(0), x.size(1) - 1]):
        x[i, j + 1] = x[i, j + 1] + 0.5 * x[i, j]


@kernel()
def add_transposed(x: torch.Tensor) -> None:
    for i, j in hl.grid([x.size(0), x.size(0)]):
        x[i, j] = x[i, j] + 0.5 * x[j, i]


@kernel()
def put_by_column(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    for i, j in hl.grid(x.shape):
        out[i, idx[j]] = x[i, j]


def _in_order(x: torch.Tensor) -> dict[helion.Kernel, tuple[list, list]]:
    """Per kernel its other arguments, and all of them after the loops in order."""
    rows, columns = x.shape
    total = 0.0
    s, c = torch.zeros(rows), torch.zeros(columns)
    below, right, both = x.clone(), x.clone(), x.clone()
    idx = (
        torch.arange(columns) * 3 % 23
    )  # distinct: the iterations over j have no order
    put = torch.zeros(rows, 23)
    for i in range(rows):
        for j in range(columns):
            s[i] = s[i] * 0.5 + x[i, j]
            c[j] = c[j] * 0.5 + x[i, j]
            total = total * 0.5 + float(x[i, j])
            if i + 1 < rows:
                below[i + 1, j] += 0.5 * below[i, j]
            if j + 1 < columns:
                right[i, j + 1] += 0.5 * right[i, j]
            if j < rows:
                both[i, j] += 0.5 * both[j, i]
            put[i, idx[j]] = x[i, j]
    zeros, of_columns = torch.zeros(rows), torch.zeros(columns)
    return {
        row_sums: ([zeros], [x, x.sum(1)]),
        decayed_rows: ([zeros], [x, s]),
        decayed_rows_inside: ([zeros], [x, s]),
        last_column: ([zeros], [x, x[:, -1]]),
        rows_and_columns: ([zeros, of_columns], [x, s, c]),
        rows_and_total: ([zeros, torch.zeros(1)], [x, x.sum(1), torch.tensor([total])]),
        down: ([], [below]),
        across: ([], [right]),
        add_transposed: ([], [both]),
        put_by_column: ([idx, torch.zeros(rows, 23)], [x, idx, put]),
    }


_IN_PARALLEL = {
    row_sums,
    decayed_rows,
    last_column,
    across,
    put_by_column,
}


@pytest.mark.parametrize("static", [True, False])
def test_order(static: bool) -> None:
    torch.manual_seed(0)
    x = torch.randint(-9, 9, (13, 21)).float()
    for fn, (others, expected) in _in_order(x).items():
        args = [x.clone(), *(other.clone() for other in others)]
        same = helion.kernel(
            fn.fn, backend="mlir", static_shapes=static, config=fn.configs[0]
        )
        assert ("scf.forall" in str(generate_mlir(same, args))) == (
            fn in _IN_PARALLEL
        ), fn.name
        same(*args)
        for got, wanted in zip(args, expected, strict=True):
            torch.testing.assert_close(got, wanted, msg=fn.name)


# --- what it says -------------------------------------------------------------------


def warnings_of(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == LOGGER and record.levelno >= logging.WARNING
    ]


def test_a_sequential_grid_warns_once(caplog: pytest.LogCaptureFixture) -> None:
    args = [torch.randn(4, 64), hl.constexpr(4)]
    for _ in range(2):
        assert "scf.forall" not in str(generate_mlir(chunk_maxima, args))
    (message,) = warnings_of(caplog)
    assert message.startswith("chunk_maxima: the grid loop runs on one thread")
    assert "'out'" in message
    assert "tile.id" in message


def test_the_form_it_recommends_is_parallel(caplog: pytest.LogCaptureFixture) -> None:
    args = [torch.randn(4, 64), hl.constexpr(4)]
    assert "scf.forall" in str(generate_mlir(chunk_maxima_by_id, args))
    assert not warnings_of(caplog)


def test_one_iteration_doesnt_warn(caplog: pytest.LogCaptureFixture) -> None:
    generate_mlir(chunk_maxima, [torch.randn(1, 16), hl.constexpr(1)])
    assert not warnings_of(caplog)


def test_stores_at_tensor_positions_run_in_parallel(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, LOGGER)
    args = [torch.arange(16), torch.randn(16), torch.zeros(40)]
    assert "scf.forall" in str(generate_mlir(put, args))
    assert not caplog.records


def test_in_order_on_request_only_informs(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``HELION_MLIR_GRID_PROGRAMS=0`` (for A/B checks): in order, as before."""
    monkeypatch.setenv("HELION_MLIR_GRID_PROGRAMS", "0")
    caplog.set_level(logging.INFO, LOGGER)
    fn = helion.kernel(
        put.fn, backend="mlir", static_shapes=True, config=put.configs[0]
    )
    args = [torch.arange(16), torch.randn(16), torch.zeros(40)]
    assert "scf.forall" not in str(generate_mlir(fn, args))
    assert not warnings_of(caplog)
    assert any("positions read from a tensor" in r.getMessage() for r in caplog.records)


def test_a_tensor_at_positions_doesnt_hide_another(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Each tensor is judged by its own accesses: 'out' isn't owned, whatever 'seen'
    does."""
    x = torch.randn(64)
    assert "scf.forall" not in str(generate_mlir(read_back, [x, torch.zeros(64)]))
    args = [x, torch.zeros(64), torch.randperm(64), torch.zeros(64)]
    assert "scf.forall" not in str(generate_mlir(read_back_and_put, args))
    first, second = warnings_of(caplog)
    assert first.startswith("read_back: the grid loop runs on one thread")
    assert second.startswith("read_back_and_put: the grid loop runs on one thread")
    assert "'out'" in second


def test_owned_tensor_beside_one_at_positions_doesnt_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    args = [torch.randn(64), torch.zeros(64), torch.randperm(64), torch.zeros(64)]
    assert "scf.forall" in str(generate_mlir(read_back_by_tiles_and_put, args))
    assert not warnings_of(caplog)
