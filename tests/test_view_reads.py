"""Reads through views of written tensors: right or refused, never silently stale.

Each case in ``view_read_cases`` is honoured or refused on the CPU, with a new input
per call: an output's block is reused, so a repeated input would pass by accident.
"""

# ruff: noqa: FURB118
from __future__ import annotations

from unittest import mock

import helion
import helion.language as hl
import pytest
import torch

from tests import view_read_cases as cases

import helion_mlir_backend
from helion_mlir_backend._compiler.mlir import driver
from helion_mlir_backend._compiler.mlir.support import UnsupportedOperationError

REFUSED = frozenset(
    {
        "A_w1_r2_reshape",
        "C4_same_tile_w_then_r_1loop",
        "C5_w1_r2_and_w2",
        "D_two_views",
        "F1_two_written_views",
        "F2_write_through_view_read_base",
        "G1_transpose_w1_r2",
        "G2_every_other_w1_r2",
        "G4_strided_inout_w1_r2",
        "G5_misaligned_view_w1_r2",
        "G6_neg_view_w1_r2",
        "G7_gemm_through_view_w1_r2",
        "J1_nobarrier_w_then_r",
        "L1_seq_w1_forall_r2",
        "L2_forall_w1_seq_r2",
        "L3_seq_w1_seq_r2",
        "N2_caller_view_w1_r2",
        "N3_inplace_read_later_phase",
        "O_w1_r2_w3",
        "P1_host_slice_written_param_read_later",
        "P2_host_reshape_written_param_read_later",
        "P3_host_slice_of_caller_alias",
        "P4_host_reshape_alias_of_caller_alias",
        "P5_view_of_view_local",
        "P6_view_of_view_of_written_param",
        "Q1_global_w1_r2",
        "Q4_default_arg_w1_r2",
        "Q5_global_view_written_by_host_local",
        "T4_partial_store_elsewhere",
        "T5_exclusive_if_branches",
        "U2_range_read_then_store",
        "U5_dynamic_while_read_then_store",
        "U6_range_second_phase",
    }
)
"""On the CPU, a read after a store into its elements is refused, whatever took the
view: T4 and T5 too, conservatively (store and read miss each other at run time). The
others are right on the CPU, as they were before the read order rule."""


WRITTEN_TWICE = frozenset({"F1_two_written_views"})
"""Two written tensors sharing memory: refused before the read order is looked at."""


def _kernel(case: dict) -> helion.Kernel:
    return helion.kernel(
        case["fn"],
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[8] * case["blocks"]),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )


def _as_list(value: object) -> list[torch.Tensor]:
    return list(value) if isinstance(value, (tuple, list)) else [value]


@pytest.mark.parametrize(
    ("left", "right", "expected"),
    [
        (lambda t: t[:, ::2], lambda t: t[:, 1::2], False),
        (lambda t: t[:, ::2], lambda t: t[:, ::4], True),
        (lambda t: t[:4], lambda t: t[4:], False),
        (lambda t: t[:5], lambda t: t[4:], True),
        (lambda t: t.t(), lambda t: t, True),
        (lambda t: t[:, :2], lambda t: t[:, 2:4], False),
        (lambda t: t[:0], lambda t: t, False),
    ],
)
def test_share_elements(left: object, right: object, expected: bool) -> None:
    """Elements, not byte spans: interleaved views share none."""
    tensor = torch.zeros(8, 8)
    assert driver._share_elements(left(tensor), right(tensor)) is expected


def test_share_elements_of_other_element_sizes_are_shared() -> None:
    tensor = torch.zeros(8, dtype=torch.float32)
    bytes_view = torch.frombuffer(tensor.numpy(), dtype=torch.uint8)
    assert driver._share_elements(tensor, bytes_view) is True


@pytest.mark.parametrize("name", sorted(cases.CASES))
def test_case(name: str) -> None:
    case = cases.CASES[name]
    kernel = _kernel(case)
    for call in range(2):
        torch.manual_seed(call)
        x = torch.randn(cases.M, cases.N)
        make = case["args"] or (lambda value: (value,))
        expected = _as_list(case["ref"](*[v.clone() for v in make(x.clone())]))
        if name in REFUSED:
            message = "share memory" if name in WRITTEN_TWICE else "two kernel calls"
            with pytest.raises(UnsupportedOperationError, match=message):
                kernel(*make(x))
            continue
        for out, ref in zip(_as_list(kernel(*make(x))), expected, strict=True):
            assert torch.allclose(out, ref, atol=1e-5, rtol=1e-5), name


def test_read_after_a_store_is_refused_on_the_plan_path_too() -> None:
    """The native plan's first call goes through ``call_entry``; a call it can't plan
    goes through it each time: a second call is refused like the first."""
    kernel = _kernel(cases.CASES["N2_caller_view_w1_r2"])
    make = cases.CASES["N2_caller_view_w1_r2"]["args"]
    for call in range(3):
        torch.manual_seed(call)
        with pytest.raises(UnsupportedOperationError, match="two kernel calls"):
            kernel(*make(torch.randn(cases.M, cases.N)))


@pytest.mark.parametrize(
    ("span", "expected"),
    [
        ((0, 10), False),
        ((0, 11), True),
        ((15, 20), True),
        ((30, 40), False),
        ((0, 100), True),
        ((25, 26), False),
        ((39, 41), True),
        ((55, 60), False),
    ],
)
def test_overlaps_any_of_sorted_spans(span: tuple[int, int], expected: bool) -> None:
    """The search covers an input wider than the spans it overlaps, and each side."""
    tensor = mock.Mock()
    tensor.numel.return_value = span[1] - span[0]
    with mock.patch.object(driver, "_byte_span", return_value=span):
        assert driver._overlaps_any(tensor, [(10, 20), (40, 50)]) is expected


def _scale_then_sum_pairs(x: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    rows = x.size(0)
    panels = hl.specialize(scratch.size(1))
    columns = hl.specialize(scratch.size(2))
    hl.specialize(scratch.size(3))
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(x.size(3))
    pairs = scratch.view(
        scratch.size(0), scratch.size(1) * scratch.size(2), scratch.size(3)
    )
    out = torch.empty((rows, panels * columns), dtype=x.dtype, device=x.device)
    for tm, tp in hl.tile([rows, panels]):
        scratch[tm, tp, :, :] = x[tm, tp, :, :] * 2.0
    hl.barrier()
    for tm, tn in hl.tile([rows, panels * columns]):
        out[tm, tn] = pairs[tm, tn, 0] + pairs[tm, tn, 1]
    return out


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_reshape_of_a_parameter_written_in_the_phase_before(static: bool) -> None:
    """A later phase reads a written parameter through its host reshape: the reshape
    aliases the parameter, also where its row count is a runtime size (its storage
    offset is then a symbol, as the parameter's). New values and rows per call."""
    kernel = helion.kernel(
        _scale_then_sum_pairs,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4, 1, 4, 8]),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    storage = torch.zeros(12, 4, 8, 2)
    for call, (rows, first) in enumerate([(8, None), (8, 0), (6, 0), (5, 3), (8, 4)]):
        torch.manual_seed(call)
        x = torch.randn(rows, 4, 8, 2)
        # The first call's is a tensor of its own (strides known), the others rows
        # of a larger one.
        if first is None:
            scratch = torch.zeros(rows, 4, 8, 2)
        else:
            scratch = storage[first : first + rows]
        out = kernel(x, scratch)
        torch.testing.assert_close(out, (x * 2.0).view(rows, 32, 2).sum(-1))
        torch.testing.assert_close(scratch, x * 2.0)
    # The view is device code's only: it keeps the native calls.
    run = kernel.bind((x, scratch))._run
    assert type(run).__name__ == "KernelRun"
    assert run.native_calls > 0


def _view_also_returned(
    x: torch.Tensor, scratch: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows = x.size(0)
    flat = scratch.view(scratch.size(0), scratch.size(1) * scratch.size(2))
    out = torch.empty((rows, flat.size(1)), dtype=x.dtype, device=x.device)
    for tm, tp in hl.tile([rows, scratch.size(1)]):
        scratch[tm, tp, :] = x[tm, tp, :] * 2.0
    hl.barrier()
    for tm, tn in hl.tile([rows, flat.size(1)]):
        out[tm, tn] = flat[tm, tn] + 1.0
    return out, flat


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_view_that_host_code_reads_is_kept(static: bool) -> None:
    """A host view also used by host code (here returned) is still made."""
    kernel = helion.kernel(
        _view_also_returned,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4, 1, 4, 8]),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    for call in range(3):
        torch.manual_seed(call)
        x, scratch = torch.randn(8, 4, 8), torch.zeros(8, 4, 8)
        out, flat = kernel(x, scratch)
        torch.testing.assert_close(out, (x * 2.0).view(8, 32) + 1.0)
        assert flat.data_ptr() == scratch.data_ptr()
        torch.testing.assert_close(flat, (x * 2.0).view(8, 32))


def _rows_by_argument(x: torch.Tensor, buf: torch.Tensor, rows: int) -> torch.Tensor:
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf.view(rows, 2, 8)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        out[t, :] = view[t, :, :].reshape(16) + x[t, :]
    return out


def _rows_of_another(x: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf.view(x.size(0), 2, 8)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        out[t, :] = view[t, :, :].reshape(16) + x[t, :]
    return out


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    ("fn", "args", "wrong"),
    [(_rows_by_argument, (4,), (4, 3)), (_rows_of_another, (), (6,))],
)
def test_view_of_sizes_that_do_not_fit(
    fn: object, args: tuple, wrong: tuple, static: bool
) -> None:
    """The view isn't made per call; its error still comes, from the trace for the
    sizes that don't fit."""
    kernel = helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[]),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    x, buf = torch.randn(4, 16), torch.randn(4, 16)
    for _ in range(2):
        torch.testing.assert_close(kernel(x, buf, *args), x + buf, rtol=0, atol=0)
    rows, *others = wrong
    with pytest.raises(helion.exc.TorchOpTracingError, match="is invalid for input"):
        kernel(x, torch.randn(rows, 16), *others)


def test_views_with_an_offset_alias_their_parameter() -> None:
    """Rows from the middle of a tensor: the view's storage offset is its
    parameter's, not 0."""
    kernel = helion.kernel(
        _scale_then_sum_pairs,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[4, 1, 4, 8]),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    storage = torch.zeros(12, 4, 8, 2)
    for call in range(2):
        torch.manual_seed(call)
        x = torch.randn(8, 4, 8, 2)
        out = kernel(x, storage[2:10])
        torch.testing.assert_close(out, (x * 2.0).view(8, 32, 2).sum(-1))
        assert not storage[:2].any()
        assert not storage[10:].any()


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_views_below_autograd_alias_their_parameter(static: bool) -> None:
    """The first call, which compiles, in the CPU kernel of a dispatcher op: views
    made there do not record their base."""
    kernel = helion.kernel(
        _scale_then_sum_pairs,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4, 1, 4, 8]),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    name = f"view_reads_{'static' if static else 'dynamic'}"
    library = torch.library.Library(name, "DEF")
    library.define("op(Tensor x) -> Tensor")
    library.impl("op", lambda x: kernel(x, torch.zeros_like(x)), "CPU")
    for call in range(2):
        torch.manual_seed(call)
        x = torch.randn(8, 4, 8, 2)
        out = getattr(torch.ops, name).op(x)
        torch.testing.assert_close(out, (x * 2.0).view(8, 32, 2).sum(-1))


def _add_one_to_bits(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    bits = x.view(torch.int32)
    out = torch.empty((m, n), dtype=torch.int32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = bits[tm, tn] + 1
    return out


def _add_one_to_negated(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    negated = torch._neg_view(x)
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        out[tm, tn] = negated[tm, tn] + 1.0
    return out


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    ("fn", "reference"),
    [
        (_add_one_to_bits, lambda x: x.view(torch.int32) + 1),
        (_add_one_to_negated, lambda x: -x + 1.0),
    ],
    ids=["dtype", "negated"],
)
def test_views_of_other_values_do_not_alias(fn, reference, static: bool) -> None:
    """Views with all of a parameter's elements in order, but read as other values."""
    kernel = helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4, 8]),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    for call in range(2):
        torch.manual_seed(call)
        x = torch.randn(8, 16)
        torch.testing.assert_close(kernel(x.clone()), reference(x), rtol=0, atol=0)


def _view_of(x: torch.Tensor, kind: str) -> torch.Tensor:
    """Views of a square ``x``, rows 1 to N of a larger tensor, with as many
    elements as ``x``: reshapes, and others that share its storage."""
    n = x.size(0)
    if kind == "same":
        return x.view(n, n)
    if kind == "unit_dim":
        return x.view(n, 1, n).squeeze(1)
    if kind == "expanded_unit_dim":
        return x.unsqueeze(1).expand(n, 1, n).squeeze(1)
    if kind == "transposed":
        return x.t()
    if kind == "permuted":
        return x.unsqueeze(0).permute(2, 1, 0).squeeze(2)
    if kind == "other_start":
        return x.as_strided((n, n), (n, 1), x.storage_offset() + n)
    if kind == "expanded_column":
        return x[:, :1].expand(n, n)
    if kind == "expanded_row":
        return x[:1].expand(n, n)
    assert kind == "overlapping"
    return x.as_strided((n, n), (1, 1), x.storage_offset())


VIEW_KINDS = (
    "same",
    "unit_dim",
    "expanded_unit_dim",
    "transposed",
    "permuted",
    "other_start",
    "expanded_column",
    "expanded_row",
    "overlapping",
)


def _read_view(x: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
    y = _view_of(x, kind)
    out = torch.empty(y.size(), dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile(y.size()):
        out[tm, tn] = y[tm, tn] + 1.0
    return out


def _write_then_read_view(x: torch.Tensor, kind: hl.constexpr) -> torch.Tensor:
    y = _view_of(x, kind)
    out = torch.empty(y.size(), dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile(x.size()):
        x[tm, tn] = x[tm, tn] * 2.0
    hl.barrier()
    for tm, tn in hl.tile(y.size()):
        out[tm, tn] = y[tm, tn] + 1.0
    return out


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize("written", [False, True], ids=["read", "written"])
@pytest.mark.parametrize("kind", VIEW_KINDS)
def test_views_that_share_storage_are_right_or_refused(
    kind: str, written: bool, static: bool
) -> None:
    """Only a view with the parameter's elements in order stands for it: any other
    is read as it is, with the values stored before the read, or refused."""
    kernel = helion.kernel(
        _write_then_read_view if written else _read_view,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[4, 8] * (1 + written)),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    try:
        for call in range(6):  # three Python calls, three native ones
            helion_mlir_backend.set_native_call(call > 2)
            torch.manual_seed(call)
            storage = torch.randn(18, 16)
            expected = storage.clone()
            if written:
                expected[1:17] *= 2.0
            reference = _view_of(expected[1:17], kind) + 1.0
            try:
                out = kernel(storage[1:17], kind)
            except UnsupportedOperationError:
                assert written
                continue
            torch.testing.assert_close(out, reference, rtol=0, atol=0)
            torch.testing.assert_close(storage, expected, rtol=0, atol=0)
    finally:
        helion_mlir_backend.set_native_call(True)


# A parameter (rows x 16) stored and read under another name, without a barrier between.
# A read of its reshape takes the tile's current value of it, or is refused. Such a view
# is no argument of the kernel (``KernelSignature.aliases``), so no call can see that it
# shares memory; a read of any other view is refused at the call.


def _halves(buf: torch.Tensor) -> torch.Tensor:
    return buf.view(buf.size(0), 2, 8)


def _same_shape(buf: torch.Tensor) -> torch.Tensor:
    return buf.view(buf.size(0), buf.size(1))


def _store_read_view(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
        out[t, :] = view[t, :, :].reshape(16) + 1.0
    return out


def _store_read_reshape(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf.reshape(buf.size(0), 2, 8)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
        out[t, :] = view[t, :, :].reshape(16) + 1.0
    return out


def _store_read_whole_slice(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf[:]
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
        out[t, :] = view[t, :] + 1.0
    return out


def _store_read_same_shape_tile(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    out = torch.empty_like(x)
    for t, c in hl.tile([x.size(0), x.size(1)]):
        buf[t, c] = x[t, c] * 2.0
        out[t, c] = view[t, c] + 1.0
    return out


def _store_read_transposed(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf.t()
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
        out[t, :] = view[:, t] + 1.0
    return out


def _store_read_slice(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf[:, 8:]
    out = torch.empty((x.size(0), 8), dtype=x.dtype, device=x.device)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
        out[t, :] = view[t, :] + 1.0
    return out


def _store_read_other_dtype(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf.view(torch.int32)
    out = torch.empty(x.size(), dtype=torch.int32, device=x.device)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
        out[t, :] = view[t, :] + 1
    return out


def _store_view_read_parameter(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        view[t, :, :] = x[t, :].reshape(2, 8) * 2.0
        out[t, :] = buf[t, :] + 1.0
    return out


def _store_view_read_other_view(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    quarters = buf.view(buf.size(0), 4, 4)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        view[t, :, :] = x[t, :].reshape(2, 8) * 2.0
        out[t, :] = quarters[t, :, :].reshape(16) + 1.0
    return out


def _store_one_read_its_half(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    out = torch.empty((x.size(0), 8), dtype=x.dtype, device=x.device)
    for t in hl.grid(x.size(0)):
        buf[t, 0] = x[t, 0] * 2.0
        out[t, :] = view[t, 0, :] + 1.0
    return out


def _store_read_in_nested_loop(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
        for c in hl.grid(16):
            out[t, c] = view[t, c] + 1.0
    return out


def _store_read_next_grid(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
    for t in hl.grid(x.size(0)):
        out[t, :] = view[t, :, :].reshape(16) + 1.0
    return out


def _earlier_iterations_same_shape(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        for c in hl.grid(16):
            out[t, c] = view[t, :].sum(-1) + x[t, c]
            buf[t, c] = x[t, c] * 2.0
    return out


def _earlier_iterations_transposed(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf.t()
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        for c in hl.grid(16):
            out[t, c] = view[:, t].sum(-1) + x[t, c]
            buf[t, c] = x[t, c] * 2.0
    return out


def _earlier_iterations_slice(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf[:, 1:]
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        for c in hl.grid(16):
            out[t, c] = view[t, :].sum(-1) + x[t, c]
            buf[t, c] = x[t, c] * 2.0
    return out


def _earlier_iterations_parameter(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        for c in hl.grid(16):
            out[t, c] = buf[t, :].sum(-1) + x[t, c]
            buf[t, c] = x[t, c] * 2.0
    return out


def _own_element_transposed(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = buf.t()
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        for c in hl.grid(16):
            out[t, c] = view[c, t] + 1.0
            buf[t, c] = x[t, c] * 2.0
    return out


def _own_element_same_shape(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        for c in hl.grid(16):
            out[t, c] = view[t, c] + 1.0
            buf[t, c] = x[t, c] * 2.0
    return out


def _read_then_store(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        out[t, :] = view[t, :, :].reshape(16) + 1.0
        buf[t, :] = x[t, :] * 2.0
    return out


def _store_one_read_other_half(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    out = torch.empty((x.size(0), 8), dtype=x.dtype, device=x.device)
    for t in hl.grid(x.size(0)):
        buf[t, 0] = x[t, 0] * 2.0
        out[t, :] = view[t, 1, :] + 1.0
    return out


def _store_or_read(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        out[t, :] = x[t, :]
        if x[t, 0] > 20.0:
            buf[t, :] = x[t, :] * 2.0
        else:
            out[t, :] = view[t, :] + 1.0
    return out


def _store_barrier_read(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        buf[t, :] = x[t, :] * 2.0
    hl.barrier()
    for t in hl.grid(x.size(0)):
        out[t, :] = view[t, :, :].reshape(16) + 1.0
    return out


def _store_tile_read_row(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _halves(buf)
    out = torch.empty_like(x)
    for t, c in hl.tile([x.size(0), x.size(1)]):
        buf[t, c] = x[t, c] * 2.0
        out[t, c] = view[t, :, :].sum(-1).sum(-1, keepdim=True) + x[t, c]
    return out


def _running_sums(x: torch.Tensor, buf: torch.Tensor) -> torch.Tensor:
    """The row sums of ``buf`` while ``x * 2`` replaces it column by column."""
    stored = x * 2.0
    rows = []
    for c in range(16):
        rows.append(torch.cat([stored[:, :c], buf[:, c:]], 1).sum(1) + x[:, c])
    return torch.stack(rows, 1)


def _view_kernel(fn: object, static: bool) -> helion.Kernel:
    tiles = (_store_read_same_shape_tile, _store_tile_read_row)
    blocks = [1, 8] if fn in tiles else []
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=blocks),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    ("fn", "message"),
    [
        (_store_tile_read_row, "reading 'buf' itself, hl.barrier"),
        (_store_read_transposed, "two kernel calls"),
        (_store_read_slice, "two kernel calls"),
        (_store_read_other_dtype, "two kernel calls"),
        (_store_view_read_parameter, "two kernel calls"),
        (_store_view_read_other_view, "two kernel calls"),
        (_earlier_iterations_transposed, "two kernel calls"),
        (_earlier_iterations_slice, "two kernel calls"),
    ],
)
def test_view_read_after_a_store_without_a_barrier_is_refused(
    fn: object, message: str, static: bool
) -> None:
    kernel = _view_kernel(fn, static)
    x = torch.arange(64.0).view(4, 16)
    buf = torch.full_like(x, 100.0)
    with pytest.raises(UnsupportedOperationError, match=message):
        kernel(x, buf)
    assert (buf == 100.0).all()


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    ("fn", "reference"),
    [
        (_store_read_view, lambda x, buf: x * 2.0 + 1.0),
        (_store_read_reshape, lambda x, buf: x * 2.0 + 1.0),
        (_store_read_whole_slice, lambda x, buf: x * 2.0 + 1.0),
        (_store_read_same_shape_tile, lambda x, buf: x * 2.0 + 1.0),
        (_store_read_in_nested_loop, lambda x, buf: x * 2.0 + 1.0),
        (_store_read_next_grid, lambda x, buf: x * 2.0 + 1.0),
        (_store_barrier_read, lambda x, buf: x * 2.0 + 1.0),
        (_read_then_store, lambda x, buf: buf + 1.0),
        (_own_element_same_shape, lambda x, buf: buf + 1.0),
        (_own_element_transposed, lambda x, buf: buf + 1.0),
        (_earlier_iterations_parameter, _running_sums),
        (_earlier_iterations_same_shape, _running_sums),
    ],
)
def test_view_read_sees_the_stores_before_it(
    fn: object, reference: object, static: bool
) -> None:
    """The values stored before the read, in program order, and no later ones."""
    kernel = _view_kernel(fn, static)
    for call in range(2):
        x = torch.arange(64.0).view(4, 16) + call
        buf = torch.arange(64.0).view(4, 16) * 3.0 + 100.0 + call
        expected = reference(x, buf.clone())
        torch.testing.assert_close(kernel(x, buf), expected, rtol=0, atol=0)
        torch.testing.assert_close(buf, x * 2.0, rtol=0, atol=0)


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_view_read_of_elements_the_store_misses(static: bool) -> None:
    """Other elements of the same row, some of them, and a store in the branch not
    taken."""
    x = torch.arange(64.0).view(4, 16)
    start = torch.arange(64.0).view(4, 16) * 3.0 + 100.0
    buf = start.clone()
    out = _view_kernel(_store_one_read_other_half, static)(x, buf)
    torch.testing.assert_close(out, start[:, 8:] + 1.0, rtol=0, atol=0)
    stored = torch.cat([x[:, :1] * 2.0, start[:, 1:]], 1)
    torch.testing.assert_close(buf, stored, rtol=0, atol=0)

    buf = start.clone()
    out = _view_kernel(_store_one_read_its_half, static)(x, buf)
    torch.testing.assert_close(out, stored[:, :8] + 1.0, rtol=0, atol=0)
    torch.testing.assert_close(buf, stored, rtol=0, atol=0)

    buf = start.clone()
    out = _view_kernel(_store_or_read, static)(x, buf)
    taken = x[:, :1] > 20.0
    torch.testing.assert_close(out, torch.where(taken, x, start + 1), rtol=0, atol=0)
    stored = torch.where(taken, x * 2.0, start)
    torch.testing.assert_close(buf, stored, rtol=0, atol=0)


def _store_read_wider_rank(x, buf):
    view = buf.view(buf.size(0), 1, buf.size(1))
    out = torch.empty_like(x)
    for t, c in hl.tile([x.size(0), x.size(1)]):
        buf[t, c] = x[t, c] * 2.0
        out[t, c] = view[t, 0, c] + 1.0
    return out


def _store_row_read_wider_rank(x, buf):
    view = buf.view(buf.size(0), 1, buf.size(1))
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        for c in hl.tile(x.size(1)):
            buf[t, c] = x[t, c] * 2.0
        for c in hl.tile(x.size(1)):
            out[t, c] = view[t, 0, c] + 1.0
    return out


def _store_read_at_rows_of_a_tensor(x, buf, rows):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        row = rows[t]
        buf[row, :] = x[t, :] * 2.0
        out[t, :] = view[row, :] + 1.0
    return out


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    ("fn", "block_sizes"),
    [(_store_read_wider_rank, [1, 8]), (_store_row_read_wider_rank, [1, 8, 8])],
)
def test_view_of_runtime_row_sizes_read_after_a_store(
    fn: object, block_sizes: list[int], static: bool
) -> None:
    """Rows of a runtime size, which the view has in another dim: right with static
    sizes if the tile holds the whole row, refused otherwise."""
    kernel = helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=block_sizes),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    x = torch.arange(64.0).view(4, 16)
    buf = torch.full_like(x, 100.0)
    if static and fn is _store_row_read_wider_rank:
        torch.testing.assert_close(kernel(x, buf), x * 2.0 + 1.0, rtol=0, atol=0)
        torch.testing.assert_close(buf, x * 2.0, rtol=0, atol=0)
        return
    with pytest.raises(UnsupportedOperationError, match="a view of 'buf', after a"):
        kernel(x, buf)
    assert (buf == 100.0).all()


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_view_read_of_a_parameter_all_iterations_store_to(static: bool) -> None:
    """The grid's iterations share the parameter: they store to rows read from a
    tensor. No iteration has a part of its own for the view: refused."""
    x = torch.arange(64.0).view(4, 16)
    buf = torch.full_like(x, 100.0)
    kernel = _view_kernel(_store_read_at_rows_of_a_tensor, static)
    with pytest.raises(UnsupportedOperationError, match="a view of 'buf', after a"):
        kernel(x, buf, torch.tensor([2, 0, 3, 1]))
    assert (buf == 100.0).all()


def _count_up_while_the_view_is_below(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    out = torch.empty_like(x)
    for t in hl.grid(x.size(0)):
        steps = hl.zeros([], dtype=torch.int32)
        while (view[t, 0] < x[t, 0]) & (steps < 20):
            buf[t, :] = buf[t, :] + 1.0
            steps = steps + 1
        out[t, :] = steps.float() + x[t, :] * 0.0
    return out


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_while_condition_sees_the_body_s_stores(static: bool) -> None:
    """The condition reads the view again after each run of the body. The count ends
    the loop if it reads old values."""
    x = torch.tensor([3.0, 0.0, 7.0]).unsqueeze(1).expand(3, 16).contiguous()
    buf = torch.zeros(3, 16)
    out = _view_kernel(_count_up_while_the_view_is_below, static)(x, buf)
    torch.testing.assert_close(out, x, rtol=0, atol=0)
    torch.testing.assert_close(buf, x, rtol=0, atol=0)


def _add_rows_in_nested_loop(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    for t in hl.grid(x.size(0)):
        for c in hl.grid(16):
            buf[t, c] = x[t, c] + 1.0
    return buf


def test_nested_loop_called_in_place() -> None:
    """The input is the tensor stored to: each iteration has its own element. One
    element further on, each reads what the one before stored: refused."""
    kernel = _view_kernel(_add_rows_in_nested_loop, True)
    for call in range(2):
        x = torch.arange(64.0).view(4, 16) + call
        expected = x + 1.0
        torch.testing.assert_close(kernel(x, x), expected, rtol=0, atol=0)
    row = torch.zeros(17)
    with pytest.raises(UnsupportedOperationError, match="two kernel calls"):
        _view_kernel(_add_rows_in_nested_loop, True)(
            row[:16].view(1, 16), row[1:].view(1, 16)
        )


# A loop of two dims, one of which (``k``) indexes neither the load nor the store: each of
# its iterations reads the sums that the ones before it stored.


def _sum_tiles_columns_first(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    for t in hl.grid(x.size(0)):
        for c, k in hl.tile([16, 8]):
            buf[t, c] = view[t, c] + x[t, c, k].sum(-1)


def _sum_tiles_columns_last(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    for t in hl.grid(x.size(0)):
        for k, c in hl.tile([8, 16]):
            buf[t, c] = view[t, c] + x[t, c, k].sum(-1)


def _sum_tiles_nested(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    for t in hl.grid(x.size(0)):
        for c in hl.tile(16):
            for k in hl.tile(8):
                buf[t, c] = view[t, c] + x[t, c, k].sum(-1)


def _sum_grid_columns_first(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    for t in hl.grid(x.size(0)):
        for c, k in hl.grid([16, 8]):
            buf[t, c] = view[t, c] + x[t, c, k]


def _sum_grid_columns_last(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    for t in hl.grid(x.size(0)):
        for k, c in hl.grid([8, 16]):
            buf[t, c] = view[t, c] + x[t, c, k]


def _sum_grids_nested(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(buf.size(1))
    view = _same_shape(buf)
    for t in hl.grid(x.size(0)):
        for c in hl.grid(16):
            for k in hl.grid(8):
                buf[t, c] = view[t, c] + x[t, c, k]


def _sum_of_a_transposed_argument(x, buf, view):
    hl.specialize(x.size(1))
    hl.specialize(x.size(2))
    hl.specialize(buf.size(1))
    hl.specialize(view.size(0))
    for t in hl.grid(x.size(0)):
        for c, k in hl.grid([16, 8]):
            buf[t, c] = view[c, t] + x[t, c, k]


def _add_sums_of_chunks(x, w, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    hl.specialize(w.size(0))
    for t in hl.grid(x.size(0)):
        for k, c in hl.tile([8, 16]):
            buf[t, c] = x[t, c] + w[k].sum(-1)


def _chunk_kernel(fn: object, static: bool, chunk: int = 4) -> helion.Kernel:
    blocks = {
        _sum_tiles_columns_first: [8, chunk],
        _sum_tiles_columns_last: [chunk, 8],
        _sum_tiles_nested: [8, chunk],
        _add_sums_of_chunks: [chunk, 8],
    }
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=blocks.get(fn, [])),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize(
    "fn",
    [
        _sum_tiles_columns_first,
        _sum_tiles_columns_last,
        _sum_tiles_nested,
        _sum_grid_columns_first,
        _sum_grid_columns_last,
        _sum_grids_nested,
    ],
)
def test_loop_of_two_dims_sees_its_earlier_stores(fn: object, static: bool) -> None:
    """The same sums as from the two loops nested."""
    kernel = _chunk_kernel(fn, static)
    x = torch.arange(384.0).view(3, 16, 8)
    buf = torch.arange(48.0).view(3, 16)
    expected = buf + x.sum(-1)
    kernel(x, buf)
    torch.testing.assert_close(buf, expected, rtol=0, atol=0)


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
def test_loop_of_two_dims_refuses_a_transposed_argument(static: bool) -> None:
    buf = torch.zeros(3, 16)
    with pytest.raises(UnsupportedOperationError, match="two kernel calls"):
        _chunk_kernel(_sum_of_a_transposed_argument, static)(
            torch.ones(3, 16, 8), buf, buf.t()
        )
    assert (buf == 0.0).all()


def test_loop_of_two_dims_called_in_place() -> None:
    """The input is the tensor stored to: each chunk of ``w`` reads what the one before
    stored, unless there is one only."""
    x = torch.arange(48.0).view(3, 16)
    w = torch.arange(8.0)
    expected = x + w.sum()
    with pytest.raises(UnsupportedOperationError, match="two kernel calls"):
        _chunk_kernel(_add_sums_of_chunks, True, 4)(x, w, x)
    _chunk_kernel(_add_sums_of_chunks, True, 8)(x, w, x)
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


def _product_then_reshape(x, w, stage, out):
    hl.specialize(x.size(1))
    hl.specialize(w.size(0))
    hl.specialize(w.size(1))
    hl.specialize(stage.size(1))
    hl.specialize(out.size(1))
    hl.specialize(out.size(2))
    parts = stage.view(stage.size(0), stage.size(1) // 32, 2, 16)
    for t in hl.tile(x.size(0)):
        stage[t, :] = (x[t, :].float() @ w[:, :].float()).to(stage.dtype)
        out[t, :, :] = parts[t, :, 0, :].float() * 2.0 - parts[t, :, 1, :].float()


@pytest.mark.parametrize("static", [True, False], ids=["static", "dynamic"])
@pytest.mark.parametrize("rows", [32, 70])
def test_product_stored_and_read_in_blocks(rows: int, static: bool) -> None:
    """A tile's product, stored and read again as blocks of the row, also in a partial
    last tile: the attention kernels' staged projections."""
    kernel = helion.kernel(
        _product_then_reshape,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=[32]),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    for call in range(2):
        torch.manual_seed(call)
        x = torch.randint(-4, 5, (rows, 16)).to(torch.bfloat16)
        w = torch.randint(-2, 3, (16, 96)).to(torch.bfloat16)
        stage = torch.full((rows, 96), 9.0, dtype=torch.bfloat16)
        out = torch.zeros(rows, 3, 16)
        kernel(x, w, stage, out)
        product = x.float() @ w.float()
        parts = product.view(rows, 3, 2, 16)
        torch.testing.assert_close(stage.float(), product, rtol=0, atol=0)
        expected = parts[:, :, 0] * 2.0 - parts[:, :, 1]
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _take_the_next_row_element(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    for t in hl.grid(x.size(0)):
        for c in hl.grid(15):
            buf[t, c] = x[t, c + 1] + 1.0
    return buf


def _take_the_next_tiles_elements(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    for t in hl.grid(x.size(0)):
        for c in hl.tile(8, block_size=4):
            buf[t, c] = x[t, c.index + 1] + 1.0
    return buf


def _take_the_tiles_before(x, buf):
    hl.specialize(x.size(1))
    hl.specialize(buf.size(1))
    for t in hl.grid(x.size(0)):
        for c in hl.tile(8, block_size=4):
            buf[t, c.index + 1] = x[t, c] + 1.0
    return buf


def test_nested_loop_called_in_place_at_shifted_positions() -> None:
    """Tiles go up: a read one element ahead of the store sees no earlier iteration's
    store, one behind it does. A shifted grid position may go down: refused."""
    x = torch.arange(64.0).view(4, 16)
    expected = x.clone()
    expected[:, :8] = x[:, 1:9] + 1.0
    out = _view_kernel(_take_the_next_tiles_elements, True)(x, x)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    for fn in (_take_the_tiles_before, _take_the_next_row_element):
        with pytest.raises(UnsupportedOperationError, match="two kernel calls"):
            _view_kernel(fn, True)(x, x)
