"""Loops that count down: ``range`` and ``hl.grid`` with a negative step."""

from __future__ import annotations

import helion
import helion.language as hl
import pytest
import torch

from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError


def _range(x, out):
    hl.specialize(x.size(1))
    for t in hl.grid(x.size(0)):
        for c in range(14, -1, -1):
            out[t, c] = x[t, c] + 1.0


def _grid(x, out):
    hl.specialize(x.size(1))
    for t in hl.grid(x.size(0)):
        for c in hl.grid(14, -1, -1):
            out[t, c] = x[t, c] + 1.0


def _step_past_the_end(x, out):
    hl.specialize(x.size(1))
    for t in hl.grid(x.size(0)):
        for c in range(14, -1, -4):
            out[t, c] = x[t, c] + 1.0


def _no_iteration(x, out):
    hl.specialize(x.size(1))
    for t in hl.grid(x.size(0)):
        for c in range(3, 8, -1):
            out[t, c] = x[t, c] + 1.0


def _no_iteration_of_two(x, out):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    for t in hl.grid(x.size(0)):
        for c in range(3, 8, -2):
            for k in hl.tile(x.size(2)):
                out[t, c, k] = x[t, c, k] + 1.0


def _no_iteration_of_three(x, out):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    for t in hl.grid(x.size(0)):
        for c in range(3, 8, -3):
            for k in hl.tile(x.size(2)):
                out[t, c, k] = x[t, c, k] + 1.0


def _runtime_begin(x, out):
    for t in hl.grid(x.size(0)):
        for c in range(x.size(1) - 1, -1, -3):
            out[t, c] = x[t, c] + 1.0


def _begin_at_the_row(x, out):
    hl.specialize(x.size(1))
    for t in hl.grid(x.size(0)):
        for c in range(t, -1, -2):
            out[t, c] = x[t, c] + 1.0


def _end_at_the_row(x, out):
    hl.specialize(x.size(1))
    for t in hl.grid(x.size(0)):
        for c in range(4, t, -1):
            out[t, c] = x[t, c] + 1.0


def _sum_from_the_end(x, out):
    hl.specialize(x.size(1))
    for t in hl.tile(x.size(0)):
        acc = hl.zeros([t], dtype=x.dtype)
        for c in range(15, -1, -1):
            acc = acc * 2.0 + x[t, c]
            out[t, c] = acc


def _reads_what_it_stored(x, out):
    hl.specialize(x.size(1))
    hl.specialize(out.size(1))
    for t in hl.grid(x.size(0)):
        out[t, 15] = x[t, 15]
        for c in range(14, -1, -1):
            out[t, c] = out[t, c + 1] * 2.0 + x[t, c]


def _element_before(x, out):
    hl.specialize(x.size(1))
    for t in hl.grid(x.size(0)):
        for c in range(15, 0, -1):
            out[t, c] = x[t, c - 1] + 1.0


def _tiles_inside(x, out):
    hl.specialize(x.size(1))
    for _ in hl.grid(1):
        for c in range(14, -1, -2):
            for t in hl.tile(x.size(0)):
                out[t, c] = x[t, c] + 1.0


def _outer(x, out):
    hl.specialize(x.size(1))
    hl.specialize(out.size(1))
    for t in hl.grid(x.size(0) - 1, -1, -1):
        out[t, :] = x[t, :] + 1.0


def _outer_step_past_the_end(x, out):
    hl.specialize(x.size(1))
    hl.specialize(out.size(1))
    for t in hl.grid(x.size(0) - 1, -1, -3):
        out[t, :] = x[t, :] + 1.0


def _outer_no_iteration(x, out):
    hl.specialize(x.size(1))
    hl.specialize(out.size(1))
    for t in hl.grid(0, x.size(0), -1):
        out[t, :] = x[t, :] + 1.0


def _stored(positions) -> object:
    """``x + 1`` at each row's ``positions``, zeros elsewhere."""

    def reference(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for t in range(x.size(0)):
            for c in positions(t):
                out[t, c] = x[t, c] + 1.0
        return out

    return reference


def _rows(positions) -> object:
    def reference(x: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(x)
        for t in positions(x.size(0)):
            out[t] = x[t] + 1.0
        return out

    return reference


def _scan(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    acc = torch.zeros(x.size(0))
    for c in reversed(range(x.size(1))):
        acc = acc * 2.0 + x[:, c]
        out[:, c] = acc
    return out


def _shifted(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    out[:, 1:] = x[:, :-1] + 1.0
    return out


CASES = [
    (_range, [], _stored(lambda t: range(15))),
    (_grid, [], _stored(lambda t: range(15))),
    (_step_past_the_end, [], _stored(lambda t: (14, 10, 6, 2))),
    (_no_iteration, [], _stored(lambda t: ())),
    (_runtime_begin, [], _stored(lambda t: (15, 12, 9, 6, 3, 0))),
    (_begin_at_the_row, [], _stored(lambda t: range(t, -1, -2))),
    (_end_at_the_row, [], _stored(lambda t: range(4, t, -1))),
    (_sum_from_the_end, [4], _scan),
    (_reads_what_it_stored, [], _scan),
    (_element_before, [], _shifted),
    (_tiles_inside, [4], _stored(lambda t: range(14, -1, -2))),
    (_outer, [], _rows(range)),
    (_outer_step_past_the_end, [], _rows(lambda m: range(m - 1, -1, -3))),
    (_outer_no_iteration, [], _rows(lambda m: ())),
]


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    ("fn", "block_sizes", "reference"), CASES, ids=[fn.__name__ for fn, *_ in CASES]
)
def test_loop_that_counts_down(
    fn: object, block_sizes: list[int], reference: object, static: bool
) -> None:
    kernel = helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=block_sizes),
    )
    for rows in (7, 5):
        x = torch.randint(-8, 9, (rows, 16)).float()
        out = torch.zeros_like(x)
        kernel(x, out)
        torch.testing.assert_close(out, reference(x), rtol=0, atol=0)


def test_position_before_the_tensor_is_refused() -> None:
    """The loop goes down to 0, not from 0: ``c - 1`` is -1 there."""

    def kernel(x, out):
        hl.specialize(x.size(1))
        for t in hl.grid(x.size(0)):
            for c in range(15, -1, -1):
                out[t, c] = x[t, c - 1] + 1.0

    x = torch.zeros(2, 16)
    with pytest.raises(UnsupportedOperationError):
        helion.kernel(kernel, backend="mlir", config=helion.Config())(x, x.clone())


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize("fn", [_no_iteration_of_two, _no_iteration_of_three])
def test_empty_loop_with_tiles_inside(fn: object, static: bool) -> None:
    """The partial tile inside splits a loop's whole tiles off. Here they would end at
    9, and an iteration there be past the end of 9 columns: nothing is stored."""
    kernel = helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4]),
    )
    for columns in (16, 9):
        out = torch.zeros(2, columns, 10)
        kernel(torch.zeros_like(out), out)
        assert (out == 0.0).all()
