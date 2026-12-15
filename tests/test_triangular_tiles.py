"""Inner loops bounded by an enclosing tile's position (non-rectangular iteration):
results on the CPU, including partial tiles."""

from __future__ import annotations

import logging
import operator

import helion
import helion.language as hl
from mlir import ir
from mlir.dialects import arith
import pytest
import torch

from tests.harness import check_kernel

from helion_mlir_backend._compiler.mlir.analysis.index_facts import IndexFacts
from helion_mlir_backend._compiler.mlir.analysis.index_facts import index_facts
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError


def _config(*block_sizes: int) -> helion.Config:
    return helion.Config(block_sizes=list(block_sizes))


def _kernel(fn: object, *block_sizes: int) -> object:
    return helion.kernel(
        fn, backend="mlir", static_shapes=True, config=_config(*block_sizes)
    )


def up_to_tile_end(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def behind_window(
    x: torch.Tensor, window: hl.constexpr, tile: hl.constexpr
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(max((tm.begin - window) // tile * tile, 0), tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def zero_span(x: torch.Tensor, width: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(tm.begin, tm.begin + width):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def capped(x: torch.Tensor, cap: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(min(tm.end, cap)):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def _tiles(rows: int, tile: int) -> list[tuple[int, int]]:
    return [(b, min(b + tile, rows)) for b in range(0, rows, tile)]


def _expected(x: torch.Tensor, tile: int, keys: object) -> torch.Tensor:
    """``keys(begin, end)``: the range of keys of the row tile ``begin, end``."""
    out = torch.empty_like(x)
    for begin, end in _tiles(x.size(0), tile):
        first, last = keys(begin, end)
        out[begin:end] = x[first:last].sum(0)
    return out


@pytest.mark.parametrize(
    ("rows", "row_tile", "key_tile"),
    [
        (64, 16, 8),  # every tile full
        (64, 16, 16),  # one key tile per row tile
        (64, 12, 8),  # the bound is no multiple of the key tile: partial key tiles
        (60, 16, 8),  # a partial row tile
    ],
)
def test_loop_up_to_the_tile_end(rows: int, row_tile: int, key_tile: int) -> None:
    x = torch.randn(rows, 16)
    check_kernel(
        _kernel(up_to_tile_end, row_tile, key_tile),
        lambda a: _expected(a, row_tile, lambda _, end: (0, end)),
        [x],
    )


@pytest.mark.parametrize(
    ("window", "tile", "row_tile"),
    [(16, 8, 16), (20, 8, 16), (8, 8, 16), (0, 8, 16), (24, 8, 8)],
)
def test_loop_from_a_value(window: int, tile: int, row_tile: int) -> None:
    """A lower bound that is a value, clamped to 0 and aligned down."""
    x = torch.randn(64, 16)
    check_kernel(
        _kernel(behind_window, row_tile, tile),
        lambda a, *_: _expected(
            a,
            row_tile,
            lambda begin, end: (max((begin - window) // tile * tile, 0), end),
        ),
        [x, hl.constexpr(window), hl.constexpr(tile)],
    )


def test_loop_to_a_minimum_runs_no_key_past_it() -> None:
    x = torch.randn(64, 16)
    check_kernel(
        _kernel(capped, 16, 8),
        lambda a, *_: _expected(a, 16, lambda _, end: (0, min(end, 24))),
        [x, hl.constexpr(24)],
    )


def test_a_lower_bound_proven_in_the_tensor_is_not_refused() -> None:
    """Negative: from the second row tile on, the same window stays in the tensor."""
    x = torch.randn(64, 16)

    check_kernel(
        _kernel(behind_window, 16, 8),
        lambda a, *_: _expected(a, 16, lambda b, e: (max(b - 16, 0), e)),
        [x, hl.constexpr(16), hl.constexpr(8)],
    )


def test_a_loop_that_spans_nothing_runs_no_tile() -> None:
    """Regression: ``ZeroDivisionError`` in the proof of full tiles: the tile of a
    loop whose span is 0 has size 0."""
    x = torch.randn(32, 8)
    check_kernel(
        _kernel(zero_span, 8, 4),
        lambda a, *_: torch.zeros_like(a),
        [x, hl.constexpr(0)],
    )


def test_a_loop_over_part_of_its_tile() -> None:
    """The same kernel with a span, from the same review."""
    x = torch.randn(32, 8)

    def expected(a: torch.Tensor, _: object) -> torch.Tensor:
        out = torch.zeros_like(a)
        for begin in range(0, 32, 8):
            out[begin : begin + 8] = a[begin : begin + 8].sum(0)
        return out

    check_kernel(_kernel(zero_span, 8, 4), expected, [x, hl.constexpr(8)])


def behind_dynamic(x: torch.Tensor) -> torch.Tensor:
    dim = hl.specialize(x.size(1))
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, dim], dtype=x.dtype)
        for tn in hl.tile(tm.begin - 16, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def three_levels(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(tm.end):
            for tk in hl.tile(tn.begin - 8, tn.end):
                acc = acc + x[tk, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_tile_id(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(tm.id * 16 - 16, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_tile_id_small(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(tm.id - 1, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_runtime(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(n, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_runtime_scaled(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(n * 8, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_host_offset(x: torch.Tensor, n: int) -> torch.Tensor:
    offset = n - 8
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(offset, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def store_from_runtime(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tm in hl.tile(x.size(0)):
        for tn in hl.tile(n, tm.end):
            out[tn, :] = x[tm, :].sum(0)[None, :]
    return out


def from_clamped_constexpr(x: torch.Tensor, n: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(max(n, 0), tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_tile_difference(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(tm.end - tm.begin, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_tile_remainder(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(tm.begin - tm.begin // 16 * 16, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_grid(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for i in hl.grid(-1, 1):
            for tn in hl.tile(i * 8, tm.end):
                acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_runtime_grid(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for i in hl.grid(n, n + 2):
            for tn in hl.tile(i * 8, tm.end):
                acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def from_grid_at_zero(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for i in hl.grid(0, 2):
            for tn in hl.tile(i * 8, tm.end):
                acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def top_level_grid(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.grid(-2, 2):
        for tn in hl.tile(i * 8, x.size(0)):
            out[tn, :] = x[tn, :]
    return out


def _dynamic_kernel(fn: object, *block_sizes: int) -> object:
    return helion.kernel(
        fn, backend="mlir", static_shapes=False, config=_config(*block_sizes)
    )


@pytest.mark.isolated
@pytest.mark.parametrize(
    ("make", "fn", "blocks", "extra"),
    [
        (_dynamic_kernel, behind_dynamic, (16, 8), ()),
        (_kernel, three_levels, (8, 4, 4), ()),
        (_kernel, from_tile_id, (16, 8), ()),
        (_kernel, from_tile_id_small, (16, 1), ()),
        (_kernel, from_runtime, (16, 8), (-8,)),
        (_kernel, from_runtime_scaled, (16, 8), (-1,)),
        (_kernel, from_host_offset, (16, 8), (0,)),
        (_kernel, store_from_runtime, (16, 8), (-8,)),
        (_kernel, from_grid, (16, 8), ()),
        (_kernel, from_runtime_grid, (16, 8), (-1,)),
        (_kernel, top_level_grid, (8,), ()),
        # A bound the facts cannot tell is in the tensor is refused too: a positive one.
        (_kernel, from_runtime, (16, 8), (8,)),
    ],
    ids=[
        "dynamic-shapes",
        "three-levels",
        "tile-id",
        "tile-id-small",
        "runtime",
        "runtime-scaled",
        "host-offset",
        "store",
        "grid",
        "runtime-grid",
        "top-level-grid",
        "runtime-positive",
    ],
)
def test_a_lower_bound_not_proven_in_the_tensor_is_refused(
    make: object, fn: object, blocks: tuple[int, ...], extra: tuple[int, ...]
) -> None:
    """Regression: wrong rows with no error, and for the store a write before the
    buffer (``malloc(): invalid size``). The refusal names the alternative."""
    x = torch.randn(64, 8)
    with pytest.raises(
        UnsupportedOperationError, match=r"(?s)before the tensor.*max\("
    ):
        make(fn, *blocks)(x, *extra)


def test_a_grid_from_zero_still_lowers() -> None:
    x = torch.randn(64, 8)

    def expected(a: torch.Tensor) -> torch.Tensor:
        out = torch.zeros_like(a)
        for begin in range(0, 64, 16):
            out[begin : begin + 16] = sum(
                a[i * 8 : begin + 16].sum(0) for i in range(2)
            )
        return out

    check_kernel(_kernel(from_grid_at_zero, 16, 8), expected, [x], atol=1e-3)


def scalar_runtime_index(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        out[tm, :] = x[n, :][None, :]
    return out


def test_a_runtime_negative_scalar_index_counts_from_the_end() -> None:
    """From the review: all zeros at ``n = -4`` before positions were checked."""
    x = torch.randn(64, 8) + 2.0
    check_kernel(
        _kernel(scalar_runtime_index, 16),
        lambda a, _: a[60].expand(64, -1),
        [x, -4],
    )


@pytest.mark.parametrize("n", [-8, 8, 0])
def test_a_constexpr_bound_clamped_at_zero_lowers(n: int) -> None:
    """The refusal's alternative, for a bound that is known when compiling."""
    x = torch.randn(64, 8)
    check_kernel(
        _kernel(from_clamped_constexpr, 16, 8),
        lambda a, _: _expected(a, 16, lambda _b, end: (min(max(n, 0), end), end)),
        [x, hl.constexpr(n)],
    )


def from_clamped_runtime(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(max(n, 0), tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


@pytest.mark.parametrize("n", [-8, 8, 0, 21])
def test_a_clamped_runtime_bound_lowers(n: int) -> None:
    """Helion's trace passes only ``max(n, 0)`` to the inner loop, as an expression
    of the runtime scalar: the kernel takes ``n`` at launch and clamps it there."""
    x = torch.randn(64, 8)
    check_kernel(
        _kernel(from_clamped_runtime, 16, 8),
        lambda a, _: _expected(a, 16, lambda _b, end: (min(max(n, 0), end), end)),
        [x, n],
    )


def from_clamped_remainder(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tg in hl.tile(x.size(0), block_size=1):
        for tm in hl.tile(max(tg.begin % 2 * 16, 0), x.size(1)):
            out[tg, tm, :] = x[tg, tm, :] * 2
    return out


@pytest.mark.isolated
def test_a_remainder_in_an_inner_bound_is_a_clear_error() -> None:
    """A valid kernel (reference mode matches torch) whose inner loop starts at
    ``max(16 * (g % 2), 0)``: the start reaches the loop as an expression with a
    remainder, which doesn't lower there, so the kernel is refused clearly."""
    x = torch.randn(4, 32, 8)
    expected = torch.zeros_like(x)
    for g in range(4):
        expected[g, 16 * (g % 2) :] = x[g, 16 * (g % 2) :] * 2
    reference = helion.kernel(
        from_clamped_remainder, config=_config(1, 16), ref_mode=helion.RefMode.EAGER
    )
    torch.testing.assert_close(reference(x), expected)
    with pytest.raises(UnsupportedOperationError, match="tile expression"):
        _dynamic_kernel(from_clamped_remainder, 1, 16)(x)


@pytest.mark.isolated
@pytest.mark.parametrize(
    "fn", [from_tile_difference, from_tile_remainder], ids=["difference", "remainder"]
)
def test_bounds_the_facts_cannot_prove_stay_refused(fn: object) -> None:
    """Pinned: these never go negative, but the facts do not see it (a false refusal,
    accepted: refusing is safe). This test can change if the facts learn more."""
    with pytest.raises(UnsupportedOperationError, match="before the tensor"):
        _kernel(fn, 16, 8)(torch.randn(64, 8))


# --- index_facts ---------------------------------------------------------------------


def _facts_of(build: object, leaf: IndexFacts) -> IndexFacts:
    """``build(position, index)``'s facts, ``position`` a value with facts ``leaf``."""
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        index = ir.IndexType.get()
        with ir.InsertionPoint(module.body):
            position = arith.ConstantOp(index, 12345).result

            def constant(value: int) -> ir.Value:
                return arith.ConstantOp(index, value).result

            result = build(position, constant)
            return index_facts(result, lambda v: leaf if v == position else None)


_LEAF = IndexFacts(64, 0, 448)


@pytest.mark.parametrize(
    ("build", "expected"),
    [
        (lambda p, c: arith.AddIOp(p, c(64)).result, IndexFacts(64, 64, 512)),
        (lambda p, c: arith.AddIOp(p, c(32)).result, IndexFacts(32, 32, 480)),
        (lambda p, c: arith.SubIOp(p, c(128)).result, IndexFacts(64, -128, 320)),
        (lambda p, c: arith.MulIOp(p, c(2)).result, IndexFacts(128, 0, 896)),
        (lambda p, c: arith.MulIOp(c(-1), p).result, IndexFacts(64, -448, 0)),
        (lambda p, c: arith.FloorDivSIOp(p, c(32)).result, IndexFacts(2, 0, 14)),
        (lambda p, c: arith.FloorDivSIOp(p, c(128)).result, IndexFacts(1, 0, 3)),
        (lambda p, c: arith.MaxSIOp(p, c(0)).result, IndexFacts(64, 0, 448)),
        (lambda p, c: arith.MinSIOp(p, c(96)).result, IndexFacts(32, 0, 96)),
        (
            lambda p, c: arith.MaxSIOp(arith.XOrIOp(p, c(64)).result, c(32)).result,
            IndexFacts(1, 32, None),
        ),
        (lambda p, c: arith.XOrIOp(p, c(1)).result, IndexFacts()),
        (lambda p, c: arith.MulIOp(p, p).result, IndexFacts(4096, 0, 448 * 448)),
        (
            lambda p, c: arith.MulIOp(p, arith.SubIOp(p, c(64)).result).result,
            IndexFacts(4096, -64 * 448, 448 * 384),
        ),
        (
            lambda p, c: arith.MulIOp(p, arith.XOrIOp(p, c(1)).result).result,
            IndexFacts(64),
        ),
        (
            lambda p, c: (
                arith.MulIOp(
                    p, arith.MaxSIOp(arith.XOrIOp(p, c(64)).result, c(32)).result
                ).result
            ),
            IndexFacts(64, 0, None),
        ),
        (
            lambda p, c: (
                arith.MulIOp(
                    c(-2), arith.MaxSIOp(arith.XOrIOp(p, c(64)).result, c(32)).result
                ).result
            ),
            IndexFacts(2, None, -64),
        ),
    ],
    ids=[
        "add",
        "add-other",
        "sub",
        "mul",
        "mul-negative",
        "fdiv",
        "fdiv-more",
        "max",
        "min",
        "max-of-unknown",
        "other",
        "mul-values",
        "mul-values-of-either-sign",
        "mul-unknown",
        "mul-not-negative-unbounded",
        "mul-negative-constant-unbounded",
    ],
)
def test_index_facts(build: object, expected: IndexFacts) -> None:
    assert _facts_of(build, _LEAF) == expected


_DIVISIONS = {
    "floordivsi": (arith.FloorDivSIOp, operator.floordiv),
    "divsi": (arith.DivSIOp, lambda x, d: -(-x // d) if x < 0 else x // d),
    "divui": (arith.DivUIOp, lambda x, d: (x % 2**64) // d),
}


def _division_facts(op: str, leaf: IndexFacts, divisor: int) -> IndexFacts:
    divide = _DIVISIONS[op][0]
    return _facts_of(lambda p, c: divide(p, c(divisor)).result, leaf)


@pytest.mark.parametrize(
    ("op", "leaf", "divisor", "expected"),
    [
        ("divsi", IndexFacts(1, -5, -1), 2, IndexFacts(1, -2, 0)),
        ("floordivsi", IndexFacts(1, -5, -1), 2, IndexFacts(1, -3, -1)),
        ("divsi", IndexFacts(1, -1, -1), 2, IndexFacts(1, 0, 0)),
        ("divsi", IndexFacts(32, -64, 32), 32, IndexFacts(1, -2, 1)),
        ("divsi", IndexFacts(64, -128, 448), 32, IndexFacts(2, -4, 14)),
        ("divsi", IndexFacts(1, -7, None), 4, IndexFacts(1, -1, None)),
        ("divsi", IndexFacts(1, 3, 9), 2, IndexFacts(1, 1, 4)),
        ("divsi", IndexFacts(1, -5, -1), -2, IndexFacts()),
        ("divui", IndexFacts(64, 0, 448), 32, IndexFacts(2, 0, 14)),
        ("divui", IndexFacts(64, -64, 448), 32, IndexFacts()),
        ("divui", IndexFacts(64, None, 448), 32, IndexFacts()),
    ],
    ids=[
        "trunc-negative",
        "floor-negative",
        "trunc-minus-one",
        "trunc-exact-multiples",
        "trunc-multiple-kept",
        "trunc-no-high",
        "trunc-positive",
        "trunc-negative-divisor",
        "unsigned-not-negative",
        "unsigned-may-be-negative",
        "unsigned-no-low",
    ],
)
def test_index_facts_of_divisions(
    op: str, leaf: IndexFacts, divisor: int, expected: IndexFacts
) -> None:
    """Regression: ``arith.divsi`` rounds toward zero and ``arith.divui`` reads a
    negative value as a large one, where the facts rounded down: -1 by 2 was at most
    -1, not 0."""
    assert _division_facts(op, leaf, divisor) == expected


_RANGES = [
    IndexFacts(multiple, low, high)
    for multiple in (1, 2, 4)
    for low in range(-12, 13, multiple)
    for high in range(low, 13, multiple)
]


@pytest.mark.parametrize("op", list(_DIVISIONS))
def test_index_facts_of_divisions_hold_for_every_value(op: str) -> None:
    """Every quotient of every value of small ranges, both signs, with and without
    a common multiple, satisfies the facts."""
    build, divide = _DIVISIONS[op]
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        index = ir.IndexType.get()
        with ir.InsertionPoint(module.body):
            position = arith.ConstantOp(index, 12345).result
            for divisor in (1, 2, 3, 4, 8):
                result = build(position, arith.ConstantOp(index, divisor).result).result
                for leaf in _RANGES:
                    facts = index_facts(
                        result, lambda v, leaf=leaf: leaf if v == position else None
                    )
                    for x in range(leaf.low, leaf.high + 1, leaf.multiple):
                        q = divide(x, divisor)
                        case = (leaf, divisor, x, q, facts)
                        assert facts.low is None or facts.low <= q, case
                        assert facts.high is None or q <= facts.high, case
                        assert q % (facts.multiple or 2**64) == 0, case


def behind_any_row(x: torch.Tensor, window: hl.constexpr) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm in hl.tile(x.size(0)):
        acc = hl.zeros([tm, x.size(1)], dtype=x.dtype)
        for tn in hl.tile(tm.begin - window, tm.end):
            acc = acc + x[tn, :].sum(0)[None, :]
        out[tm, :] = acc
    return out


def test_a_lower_bound_that_may_be_negative_is_refused() -> None:
    """Regression: the first row tiles read before the tensor, with no error and
    wrong rows."""
    with pytest.raises(UnsupportedOperationError, match="before the tensor"):
        _kernel(behind_any_row, 16, 8)(torch.randn(64, 16), hl.constexpr(16))


# --- bounds from runtime sizes -------------------------------------------------------


def _dynamic(fn: object, *block_sizes: int) -> object:
    return helion.kernel(
        fn, backend="mlir", static_shapes=False, config=_config(*block_sizes)
    )


def row_halves(x: torch.Tensor) -> torch.Tensor:
    """Rows in two halves, one per iteration of the outer loop: the inner loop's
    bounds are products of its position and a runtime size."""
    m = x.size(0)
    out = torch.empty_like(x)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, half + th.begin * (m - half)):
            out[tm, :] = x[tm, :] * 2
    return out


def row_halves_clamped(x: torch.Tensor) -> torch.Tensor:
    """The same, its start clamped at 0: the start reaches the inner loop as an
    expression of the outer position and the runtime size."""
    m = x.size(0)
    out = torch.empty_like(x)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(max(th.begin * half, 0), half + th.begin * (m - half)):
            out[tm, :] = x[tm, :] * 2
    return out


@pytest.mark.parametrize("fn", [row_halves, row_halves_clamped])
@pytest.mark.parametrize("block", [16, 32])
def test_inner_bounds_from_runtime_sizes(fn: object, block: int) -> None:
    """Ragged row counts, a half of 0 rows included (m below 64)."""
    kernel = _dynamic(fn, block)
    for m in (1, 31, 33, 100, 1025, 2048):
        x = torch.randn(m, 16, generator=torch.Generator().manual_seed(m))
        check_kernel(kernel, lambda a: a * 2, [x], exact=True)


def row_halves_shifted(x: torch.Tensor) -> torch.Tensor:
    m = x.size(0)
    out = torch.zeros_like(x)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half + half - 32, m):
            out[tm, :] = x[tm, :] * 2
    return out


def row_halves_scaled(x: torch.Tensor, n: int) -> torch.Tensor:
    m = x.size(0)
    out = torch.zeros_like(x)
    for th in hl.tile(2, block_size=1):
        for tm in hl.tile(th.begin * n, m):
            out[tm, :] = x[tm, :] * 2
    return out


@pytest.mark.isolated
def test_a_runtime_start_that_can_be_negative_is_refused() -> None:
    """``half - 32`` is below 0 for fewer than 64 rows."""
    with pytest.raises(UnsupportedOperationError, match="before the tensor"):
        _dynamic(row_halves_shifted, 16)(torch.randn(100, 16))


@pytest.mark.isolated
def test_a_start_from_a_scalar_of_unknown_sign_is_refused() -> None:
    """A runtime int may be negative, unlike a tensor's size."""
    with pytest.raises(UnsupportedOperationError, match="before the tensor"):
        _dynamic(row_halves_scaled, 16)(torch.randn(100, 16), 40)


# --- whole tiles of loops with runtime bounds --------------------------------------


def halves_matmul(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A contraction in an inner loop with runtime bounds: its whole tiles run a
    version without padded operands."""
    m, k = x.size(0), hl.specialize(x.size(1))
    hl.specialize(w.size(0))
    n = hl.specialize(w.size(1))
    out = torch.empty(m, n, dtype=torch.float32)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, half + th.begin * (m - half)):
            acc = hl.zeros([tm, n], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = acc + x[tm, tk] @ w[tk, :]
            out[tm, :] = acc
    return out


def halves_scaled(x: torch.Tensor) -> torch.Tensor:
    """No contraction: one version."""
    m = x.size(0)
    out = torch.empty_like(x)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, half + th.begin * (m - half)):
            out[tm, :] = x[tm, :] * 2
    return out


def _versions(text: str) -> tuple[int, int]:
    """``scf.if`` ops and padded tiles of the front end's IR."""
    return text.count("scf.if"), text.count("tensor.pad")


@pytest.mark.parametrize("block", [16, 32])
def test_whole_tiles_of_runtime_bounds_run_unpadded(
    caplog: pytest.LogCaptureFixture, block: int
) -> None:
    """Whole tiles (m = 1024: halves of 512 rows) and partial ones (the other
    counts), a half of no rows included; both versions give torch's values, and
    the grid of halves still runs in parallel (its shared output stays in place
    through the versions)."""
    from tests.test_grid_programs import _DRIVER
    from tests.test_grid_programs import _path

    from helion_mlir_backend import generate_mlir

    caplog.set_level(logging.DEBUG, _DRIVER)
    kernel = _dynamic(halves_matmul, block, 16)
    w = torch.randn(64, 48)
    ifs, pads = _versions(str(generate_mlir(kernel, [torch.randn(100, 64), w])))
    assert (ifs, pads) == (1, 1)  # The whole version has no pad, the other one has.
    for m in (1, 31, 33, 100, 1024, 1025):
        x = torch.randn(m, 64, generator=torch.Generator().manual_seed(m))
        check_kernel(kernel, operator.matmul, [x, w], atol=1e-4, rtol=1e-4)
    assert set(_path(caplog)) == {"the grid runs in parallel"}


def test_whole_tiles_need_a_contraction() -> None:
    from helion_mlir_backend import generate_mlir

    kernel = _dynamic(halves_scaled, 16)
    assert _versions(str(generate_mlir(kernel, [torch.randn(100, 16)])))[0] == 0


def matmul_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size(0), x.size(1)
    out = torch.empty(m, w.size(1), dtype=torch.float32)
    for tn in hl.tile(w.size(1)):
        for tm in hl.tile(m):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = acc + x[tm, tk] @ w[tk, tn]
            out[tm, tn] = acc
    return out


def test_static_bounds_keep_one_version() -> None:
    """With static shapes the inner loop's bounds are constants: unchanged."""
    from helion_mlir_backend import generate_mlir

    kernel = _kernel(matmul_rows, 16, 16, 16)
    text = str(generate_mlir(kernel, [torch.randn(100, 64), torch.randn(64, 48)]))
    assert _versions(text)[0] == 0


@pytest.mark.parametrize("m", [1, 16, 33, 100])
def test_whole_tiles_of_a_runtime_size(m: int) -> None:
    """``hl.tile(m)`` inside a grid: the tiles are whole except a partial last one
    (none for m = 16), whose whole-tile test fails at run time."""
    kernel = _dynamic(matmul_rows, 16, 16, 16)
    x = torch.randn(m, 64, generator=torch.Generator().manual_seed(m))
    w = torch.randn(64, 48)
    check_kernel(kernel, operator.matmul, [x, w], atol=1e-4, rtol=1e-4)


def halves_matmul_of_a_view(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """:func:`halves_matmul` on rows read through a host view of ``x``, as a fused
    MLP reads its activation: the view's row count is known inside the loop only."""
    m, pairs = x.size(0), hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(w.size(0))
    n = hl.specialize(w.size(1))
    rows = x.view(m, pairs * 2)
    out = torch.empty(m, n, dtype=torch.float32)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, half + th.begin * (m - half)):
            acc = hl.zeros([tm, n], dtype=torch.float32)
            for tk in hl.tile(pairs * 2):
                acc = acc + rows[tm, tk] @ w[tk, :]
            out[tm, :] = acc
    return out


@pytest.mark.isolated
def test_whole_tiles_of_a_view_stay_inside_it() -> None:
    """Regression: the extent of the view was defined in the loop's body, the whole
    version was dropped, and the body lowered again still as whole tiles: the
    partial last tile read and wrote past the rows (a crash in native calls)."""
    from helion_mlir_backend import generate_mlir

    kernel = _dynamic(halves_matmul_of_a_view, 16, 16)
    w = torch.randn(64, 48)
    text = str(generate_mlir(kernel, [torch.randn(100, 32, 2), w]))
    assert _versions(text) == (1, 1)
    for m in (1, 33, 100, 1025, 1025, 100):  # again: native calls
        x = torch.randn(m, 32, 2, generator=torch.Generator().manual_seed(m))
        check_kernel(
            kernel, lambda a, b: a.view(a.size(0), -1) @ b, [x, w], atol=1e-4, rtol=1e-4
        )


@pytest.mark.isolated
def test_whole_tiles_without_an_extent_before_the_loop_keep_one_version() -> None:
    """Pinned: where no extent the whole tile must stay within has a value before
    the loop, the whole version is dropped and the body lowers once more as the
    padded one, with the tile's valid size back in place (else its partial tiles
    would read and write past the rows). Forced here: no extent has one."""
    from helion_mlir_backend import generate_mlir
    from helion_mlir_backend._compiler.mlir.lowering import loops

    w = torch.randn(64, 48)
    cases = (
        (halves_matmul, (64,), operator.matmul),
        (halves_matmul_of_a_view, (32, 2), lambda a, b: a.view(a.size(0), -1) @ b),
    )
    before = loops._before
    loops._before = lambda _ctx, extent, _op: (
        extent if isinstance(extent, int) else None
    )
    try:
        for fn, columns, expected in cases:
            kernel = _dynamic(fn, 16, 16)
            text = str(generate_mlir(kernel, [torch.randn(100, *columns), w]))
            assert _versions(text) == (0, 1)
            for m in (1, 33, 100, 1024, 1025, 100):  # again: native calls
                x = torch.randn(m, *columns, generator=torch.Generator().manual_seed(m))
                check_kernel(kernel, expected, [x, w], atol=1e-4, rtol=1e-4)
    finally:
        loops._before = before
