"""The top-level grid's iterations are Helion's independent programs (no order between
them; only ``hl.barrier`` orders the grid): a tensor stored at positions read from a
tensor doesn't keep the grid in order. They run in parallel and store in place, as
Triton's programs do, while loops inside them keep their order; bufferization must not
copy the tensor they share (``check_programs_in_place``, on the buffers: a grid it
refuses is compiled in order). ``HELION_MLIR_GRID_PROGRAMS=0`` runs such grids in
order, for A/B checks."""

from __future__ import annotations

import importlib
import logging
from unittest import mock

import helion
import helion.language as hl
from mlir import ir
from mlir.passmanager import PassManager
import pytest
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend._compiler.mlir_transforms.check_programs_in_place import (
    ProgramsCopyError,
)
from helion_mlir_backend._compiler.mlir_transforms.check_programs_in_place import (
    check_function,
)
from helion_mlir_backend._compiler.targets import CpuTarget

# The module (the package exports a function of its name).
_CHECK = importlib.import_module(
    "helion_mlir_backend._compiler.mlir_transforms.check_programs_in_place"
)
_LOOPS = importlib.import_module("helion_mlir_backend._compiler.mlir.lowering.loops")


ENV = "HELION_MLIR_GRID_PROGRAMS"


def varlen_rows(x: torch.Tensor, cu: torch.Tensor, out: torch.Tensor) -> None:
    """Sequence ``s`` writes rows ``cu[s]:cu[s + 1]``."""
    for s in hl.tile(cu.size(0) - 1, block_size=1):
        for t in hl.tile(cu[s.begin], cu[s.begin + 1]):
            out[t, :] = x[t, :] * 2.0 + 1.0


def slot_rows(x: torch.Tensor, idx: torch.Tensor, state: torch.Tensor) -> None:
    """Row ``r`` updates the state slot ``idx[r]``, as a decode step does."""
    for r in hl.grid(idx.size(0)):
        state[idx[r], :] = state[idx[r], :] * 0.5 + x[r, :]


def slot_scans(
    x: torch.Tensor,
    d: torch.Tensor,
    cu: torch.Tensor,
    idx: torch.Tensor,
    state: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """A state row carried across a sequence's tokens (as a varlen prefill): read
    from slot ``idx[s]`` before the sequence, written back after it. The f32 row read
    as it is (no conversion) once made bufferization copy all slots per iteration."""
    for s, c in hl.tile([idx.size(0), state.size(1)], block_size=[1, 16]):
        st = state[idx[s], c].to(torch.float32)  # [1, C]
        for t in hl.grid(cu[s.begin], cu[s.begin + 1]):
            st = st * d[t] + x[t, c][None, :]
            out[t, c] = torch.sum(st, dim=0)
        state[idx[s], c] = st.to(state.dtype)


def masked_tail(
    x: torch.Tensor, cu: torch.Tensor, out: torch.Tensor, longest: hl.constexpr
) -> None:
    """Sequence ``s`` stores ``out[cu[s]:cu[s + 1]]`` through a tile of ``longest``
    elements masked by ``t < cu[s + 1]``: the elements the mask turns off are the
    next sequence's (valid Helion: Triton's masked lanes store nothing)."""
    for s in hl.grid(cu.size(0) - 1):
        start = cu[s]
        for t in hl.tile(start, start + longest):
            hl.store(out, [t], x[t] * 2.0 + 1.0, extra_mask=t.index < cu[s + 1])


def masked_rows(
    x: torch.Tensor, cu: torch.Tensor, out: torch.Tensor, longest: hl.constexpr
) -> None:
    """``masked_tail`` by rows: ``mask = rows < end``, the usual varlen form."""
    for s in hl.grid(cu.size(0) - 1):
        start = cu[s]
        for t in hl.tile(start, start + longest):
            rows = t.index < cu[s + 1]
            hl.store(
                out, [t, slice(None)], x[t, :] * 2.0 + 1.0, extra_mask=rows[:, None]
            )


def put_in_rows(idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    """Rows are owned by the grid; inside a row the loop stores at ``idx``, in order."""
    for r in hl.grid(v.size(0)):
        for t in hl.tile(idx.size(0)):
            out[r, idx[t]] = v[r, t]


def put_with_total(
    idx: torch.Tensor, v: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    """``total`` is shared by every iteration at no tensor position: in order."""
    for t in hl.tile(idx.size(0)):
        out[idx[t]] = v[t]
        total[0] = total[0] * 0.5 + v[t].sum()


def chunk_maxima(x: torch.Tensor, out: torch.Tensor) -> None:
    """Not owned in the recommended form, at no tensor position: in order."""
    for v, r in hl.tile([x.size(1), x.size(0)]):
        out[r, v.begin // 16] = torch.amax(x[r, v], dim=-1)


def compiled(fn: object, *blocks: int, static: bool = True) -> helion.Kernel:
    """A new kernel each time, so that none is reused from another setting."""
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=static,
        config=helion.Config(block_sizes=list(blocks)),
    )


def varlen_inputs(seqs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = torch.randint(0, 40, (seqs,), dtype=torch.int32)
    lengths[1] = 0
    cu = torch.cat([torch.zeros(1, dtype=torch.int32), lengths.cumsum(0).int()])
    x = torch.randn(int(cu[-1]), 24)
    return x, cu, torch.full_like(x, -7.0)


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


# --- in parallel, right ------------------------------------------------------------------


@pytest.mark.parametrize("static", [True, False])
def test_varlen_rows_run_in_parallel(static: bool) -> None:
    kernel = compiled(varlen_rows, 1, 8, static=static)
    x, cu, out = varlen_inputs(29)
    assert "scf.forall" in str(generate_mlir(kernel, [x, cu, out]))
    kernel(x, cu, out)
    assert torch.equal(out, x * 2.0 + 1.0)


def test_slots_run_in_parallel() -> None:
    kernel = compiled(slot_rows)
    idx = torch.randperm(90)[:33]
    x, state = torch.randn(33, 40), torch.randn(90, 40)
    expected = state.clone()
    expected[idx] = expected[idx] * 0.5 + x
    assert "scf.forall" in str(generate_mlir(kernel, [x, idx, state.clone()]))
    kernel(x, idx, state)
    assert torch.equal(state, expected)


@pytest.mark.parametrize(
    ("dtype", "width"),
    [(torch.float32, 64), (torch.bfloat16, 64), (torch.float32, 40)],
    ids=["f32", "bf16", "f32-partial-tile"],
)
def test_carried_slot_rows_lose_no_update(
    dtype: torch.dtype, width: int, caplog: pytest.LogCaptureFixture
) -> None:
    """Regression: 5 sequences x the column tiles; with the f32 state the iterations
    copied all slots and wrote them back, losing the others' rows. A partial column
    tile (40 = 16 + 16 + 8) runs in parallel too (it fell back to the order while its
    store's tile was a slice of the shared argument, before slice_regions)."""
    caplog.set_level(logging.DEBUG, _DRIVER)
    kernel = compiled(slot_scans, 1, 16)
    lengths = [5, 0, 9, 7, 3]
    cu = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    idx = torch.tensor([4, 0, 2, 5, 1], dtype=torch.int32)
    x, d = torch.randn(int(cu[-1]), width), torch.rand(int(cu[-1]))
    state = torch.randn(7, width).to(dtype)
    expected, want = state.clone().float(), torch.empty(int(cu[-1]), width)
    for s in range(len(lengths)):
        st = expected[idx[s]].clone()
        for t in range(int(cu[s]), int(cu[s + 1])):
            st = st * d[t] + x[t]
            want[t] = st
        expected[idx[s]] = st
    out = torch.zeros(int(cu[-1]), width)
    for _ in range(20):  # races show up only some of the time
        got = state.clone()
        kernel(x, d, cu, idx, got, out)
        torch.testing.assert_close(got.float(), expected.to(dtype).float())
        torch.testing.assert_close(out, want, atol=1e-2, rtol=1e-2)
    assert _path(caplog) == ["the grid runs in parallel"]


# --- what stays in order ------------------------------------------------------------------


def _short_sequences(count: int, longest: int, *width: int) -> tuple[torch.Tensor, ...]:
    lengths = torch.randint(1, 5, (count,))
    cu = torch.cat([torch.zeros(1, dtype=torch.int64), lengths.cumsum(0)]).int()
    x = torch.randn(int(cu[-1]) + longest, *width)
    want = torch.full_like(x, -7.0)
    want[: int(cu[-1])] = x[: int(cu[-1])] * 2.0 + 1.0
    return x, cu, want


@pytest.mark.parametrize(
    ("fn", "width"), [(masked_tail, ()), (masked_rows, (16,))], ids=["tail", "rows"]
)
def test_a_masked_store_keeps_the_grid_in_order(fn: object, width: tuple) -> None:
    """Regression (review of the rule): a masked store is lowered as a write-back of
    the old values where the mask is off, which in a parallel grid undid the next
    sequence's store (8 of 200 calls wrong, 64 threads). The grid stays in order."""
    kernel = compiled(fn, 16)
    x, cu, want = _short_sequences(2048, 16, *width)
    out = torch.full_like(x, -7.0)
    assert "scf.forall" not in str(generate_mlir(kernel, [x, cu, out, 16]))
    for _ in range(20):
        out = torch.full_like(x, -7.0)
        kernel(x, cu, out, 16)
        assert torch.equal(out, want)


def test_the_scalar_pipeline_keeps_the_order() -> None:
    """It runs a forall's iterations one after the other and has no check."""
    kernel = helion.kernel(
        varlen_rows,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=[1, 8], mlir_pipeline="scalar"),
    )
    x, cu, out = varlen_inputs(7)
    kernel(x, cu, out)
    assert torch.equal(out, x * 2.0 + 1.0)


def test_targets_without_grid_programs_keep_the_order() -> None:
    """A target whose bufferization the in-place check doesn't cover (XPU)."""
    x, cu, out = varlen_inputs(5)
    with mock.patch.object(CpuTarget, "grid_programs", ()):
        kernel = compiled(varlen_rows, 1, 8)
        assert "scf.forall" not in str(generate_mlir(kernel, [x, cu, out]))
    kernel = compiled(varlen_rows, 1, 8)
    assert "scf.forall" in str(generate_mlir(kernel, [x, cu, out]))


def test_a_loop_inside_keeps_its_order() -> None:
    """Repeated positions inside one iteration: the last lane's value stays."""
    kernel = compiled(put_in_rows, 8)
    idx = torch.randint(0, 5, (30,))
    v = torch.randn(17, 30)
    out = torch.zeros(17, 9)
    expected = out.clone()
    for t in range(30):
        expected[:, idx[t]] = v[:, t]
    text = str(generate_mlir(kernel, [idx, v, out.clone()]))
    assert "scf.forall" in text
    kernel(idx, v, out)
    assert torch.equal(out, expected)


def test_a_shared_tensor_at_no_tensor_position_keeps_the_order() -> None:
    kernel = compiled(put_with_total, 4)
    idx, v = torch.randperm(16), torch.randn(16)
    out, total = torch.zeros(16), torch.zeros(1)
    assert "scf.forall" not in str(generate_mlir(kernel, [idx, v, out, total]))
    expected = 0.0
    for begin in range(0, 16, 4):
        expected = expected * 0.5 + float(v[begin : begin + 4].sum())
    kernel(idx, v, out, total)
    assert torch.equal(out[idx], v)
    torch.testing.assert_close(total, torch.tensor([expected]))


def test_unowned_at_no_tensor_position_stays_in_order() -> None:
    kernel = compiled(chunk_maxima, 16, 1)
    x, out = torch.randn(4, 64), torch.zeros(4, 4)
    assert "scf.forall" not in str(generate_mlir(kernel, [x, out]))


# --- switched off (A/B checks): in order, as before ---------------------------------


@pytest.mark.parametrize("value", ["0", "off"])
def test_off_the_grid_runs_in_order(
    monkeypatch: pytest.MonkeyPatch, value: str
) -> None:
    monkeypatch.setenv(ENV, value)
    kernel = compiled(varlen_rows, 1, 8)
    x, cu, out = varlen_inputs(5)
    assert "scf.forall" not in str(generate_mlir(kernel, [x, cu, out]))
    kernel(x, cu, out)
    assert torch.equal(out, x * 2.0 + 1.0)


# --- the check: a shared region that bufferization copied -----------------------------

# One-shot bufferization with the pipeline's options, and the cleanup after it.
_BUFFERIZE = (
    "builtin.module(eliminate-empty-tensors,one-shot-bufferize{"
    "function-boundary-type-conversion=identity-layout-map "
    "bufferize-function-boundaries allow-return-allocs-from-loops},"
    "drop-equivalent-buffer-results,buffer-deallocation-pipeline,"
    "convert-bufferization-to-memref,cse,canonicalize)"
)

_SHARED = """
func.func @k(%arg0: memref<4x8xf32> {{{mark}}}, %seen_at: memref<f32>) {{
  %t = bufferization.to_tensor %arg0 restrict writable : memref<4x8xf32> to tensor<4x8xf32>
  %r = scf.forall (%i) in (4) shared_outs(%o = %t) -> (tensor<4x8xf32>) {{
    %old = tensor.extract_slice %o[0, 0] [4, 8] [1, 1]
        : tensor<4x8xf32> to tensor<4x8xf32>
    %one = arith.constant 1.0 : f32
    %e = tensor.empty() : tensor<1x8xf32>
    %f = linalg.fill ins(%one : f32) outs(%e : tensor<1x8xf32>) -> tensor<1x8xf32>
    %new = tensor.insert_slice %f into %old[%i, 0] [1, 8] [1, 1]
        : tensor<1x8xf32> into tensor<4x8xf32>
    {later}
    scf.forall.in_parallel {{
      tensor.parallel_insert_slice %new into %o[0, 0] [4, 8] [1, 1]
          : tensor<4x8xf32> into tensor<4x8xf32>
    }}
  }}
  bufferization.materialize_in_destination %r in restrict writable %arg0
      : (tensor<4x8xf32>, memref<4x8xf32>) -> ()
  return
}}
"""
# Reads the old region after the row is written into it: the write works on a copy.
_READ_AFTER = """%seen = tensor.extract %old[%i, %i] : tensor<4x8xf32>
    memref.store %seen, %seen_at[] : memref<f32>"""

# From the review (temp/rev-grid/probes/check_hidden_copy.py, collapse2): a collapse of
# a non-contiguous slice, which the analysis marks in place, but which bufferize()
# copies into a buffer and back.
_HIDDEN = """
func.func @k(%arg0: memref<4x16x2xf32> {helion.programs_shared = [0]}, %v: f32) {
  %t = bufferization.to_tensor %arg0 restrict writable
      : memref<4x16x2xf32> to tensor<4x16x2xf32>
  %r = scf.forall (%i) in (32) shared_outs(%o = %t) -> (tensor<4x16x2xf32>) {
    %old = tensor.extract_slice %o[0, 0, 0] [4, 8, 1] [1, 1, 1]
        : tensor<4x16x2xf32> to tensor<4x8xf32>
    %c = tensor.collapse_shape %old [[0, 1]] : tensor<4x8xf32> into tensor<32xf32>
    %n = tensor.insert %v into %c[%i] : tensor<32xf32>
    %e = tensor.expand_shape %n [[0, 1]] output_shape [4, 8]
        : tensor<32xf32> into tensor<4x8xf32>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %e into %o[0, 0, 0] [4, 8, 1] [1, 1, 1]
          : tensor<4x8xf32> into tensor<4x16x2xf32>
    }
  }
  bufferization.materialize_in_destination %r in restrict writable %arg0
      : (tensor<4x16x2xf32>, memref<4x16x2xf32>) -> ()
  return
}
"""


_MARK = "helion.programs_shared = [0]"
"""Shared, stored at positions read from a tensor along dim 0."""


def _check(source: str) -> None:
    with ir.Context() as context, ir.Location.unknown():
        context.allow_unregistered_dialects = True
        module = ir.Module.parse(source)
        PassManager.parse(_BUFFERIZE).run(module.operation)
        check_function(module.body.operations[0].operation)


def test_check_takes_a_region_kept_in_place() -> None:
    _check(_SHARED.format(mark=_MARK, later=""))


def test_check_refuses_a_copied_shared_region() -> None:
    with pytest.raises(ProgramsCopyError, match="writes a copy back"):
        _check(_SHARED.format(mark=_MARK, later=_READ_AFTER))


def test_check_refuses_a_copy_bufferize_makes_itself() -> None:
    """The analysis marks the collapse in place (an earlier check, run on it, passed)."""
    with pytest.raises(ProgramsCopyError, match="writes a copy back"):
        _check(_HIDDEN)


def test_check_leaves_unshared_tensors() -> None:
    """Not marked (its iterations own their regions): a copy is only slower."""
    _check(_SHARED.format(mark="helion.other", later=_READ_AFTER))
    _check(_HIDDEN.replace("helion.programs_shared = [0]", "helion.other"))


# --- a refused grid runs in order -----------------------------------------------------


def test_a_refused_grid_compiles_in_order(caplog: pytest.LogCaptureFixture) -> None:
    """The check's refusal (forced here; the lowering forked for it inherits the patch)
    compiles the grid in order, with a debug line, instead of failing."""
    caplog.set_level(logging.DEBUG, "helion_mlir_backend._compiler.mlir.driver")

    def refuse(function: object) -> None:
        if _CHECK.MARK in str(function):  # a grid that shares a tensor
            raise ProgramsCopyError("forced")

    kernel = compiled(varlen_rows, 1, 8)
    x, cu, out = varlen_inputs(23)  # shapes no other test compiles (no cached entry)
    with mock.patch.object(_CHECK, "check_function", refuse):
        kernel(x, cu, out)
    assert torch.equal(out, x * 2.0 + 1.0)
    assert any("runs in order: forced" in r.getMessage() for r in caplog.records)


# From the review's second round (temp/rev-grid/probes/check_r2_ir.py): a whole-region
# round trip wherever it sits, and destinations the check can't trace.
_IR_HEAD = """func.func @k(%arg0: memref<4x8xf32> {helion.programs_shared = [0]}, %v: f32,
             %c: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  scf.forall (%i) in (4) {
    %a = memref.alloc() : memref<4x8xf32>
    memref.copy %arg0, %a : memref<4x8xf32> to memref<4x8xf32>
    memref.store %v, %a[%i, %c0] : memref<4x8xf32>
"""
_IR_TAIL = """  }
  return
}"""
_BACK = "memref.copy %a, %arg0 : memref<4x8xf32> to memref<4x8xf32>\n"
_ROUND_TRIPS = {
    "top": _BACK,
    "in_if": "scf.if %c {\n" + _BACK + "}\n",
    "in_for": "scf.for %j = %c0 to %c2 step %c1 {\n" + _BACK + "}\n",
    "via_select": """%b = memref.alloc() : memref<4x8xf32>
    %d = arith.select %c, %arg0, %b : memref<4x8xf32>
    memref.copy %a, %d : memref<4x8xf32> to memref<4x8xf32>
""",
    "if_then_alloc": """%b = memref.alloc() : memref<4x8xf32>
    %d = scf.if %c -> (memref<4x8xf32>) {
      scf.yield %b : memref<4x8xf32>
    } else {
      scf.yield %arg0 : memref<4x8xf32>
    }
    memref.copy %a, %d : memref<4x8xf32> to memref<4x8xf32>
""",
}
# An iteration's own row (position %i along the tensor-position dim): loaded into a
# buffer of its own, changed and stored back. Not a round trip of shared data.
_OWN_ROW = """%row = memref.subview %arg0[%i, 0] [1, 8] [1, 1]
        : memref<4x8xf32> to memref<1x8xf32, strided<[8, 1], offset: ?>>
    %r = memref.alloc() : memref<1x8xf32>
    memref.copy %row, %r : memref<1x8xf32, strided<[8, 1], offset: ?>> to memref<1x8xf32>
    memref.store %v, %r[%c0, %c0] : memref<1x8xf32>
    memref.copy %r, %row : memref<1x8xf32> to memref<1x8xf32, strided<[8, 1], offset: ?>>
"""


def _check_buffers(body: str) -> None:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(_IR_HEAD + "    " + body + _IR_TAIL)
        check_function(module.body.operations[0].operation)


@pytest.mark.parametrize("case", list(_ROUND_TRIPS))
def test_check_refuses_a_round_trip_anywhere(case: str) -> None:
    with pytest.raises(ProgramsCopyError):
        _check_buffers(_ROUND_TRIPS[case])


def test_check_takes_an_iterations_own_row() -> None:
    _check_buffers(_OWN_ROW)


# --- the path compile_kernel builds ---------------------------------------------------

_DRIVER = "helion_mlir_backend._compiler.mlir.driver"


def _path(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage().split(": ", 1)[1]
        for record in caplog.records
        if record.name == _DRIVER and "the grid runs in" in record.getMessage()
    ]


def rows_at(x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor) -> None:
    """Rows at positions read from a tensor, in a grid whose column tile is partial
    (40 columns, tiles of 16): the review's second-round kernel (valid Helion)."""
    for s, c in hl.tile([idx.size(0), x.size(1)], block_size=[1, 16]):
        out[idx[s], c] = x[s, c] * 2.0


def _rows_at_args() -> tuple[torch.Tensor, ...]:
    idx = torch.randperm(71)[:64].int()
    x = torch.randn(64, 40)
    want = torch.full((71, 40), -7.0)
    want[idx.long()] = x * 2.0
    return x, idx, want


def test_rows_at_a_partial_tile_run_in_parallel_and_right(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Regression (review, second round): the partial column tile was versioned
    full/partial, each version copied the shared region in and back, and the check
    didn't see the write-backs that sink_copies_into_branches moved into the
    versions' branches: every call wrong. A shared grid isn't versioned now."""
    caplog.set_level(logging.DEBUG, _DRIVER)
    kernel = compiled(rows_at, 1, 16)
    x, idx, want = _rows_at_args()
    for _ in range(20):
        out = torch.full((71, 40), -7.0)
        kernel(x, idx, out)
        assert torch.equal(out, want)
    assert _path(caplog) == ["the grid runs in parallel"]


def test_the_check_in_the_pipeline_catches_versioned_copies(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the versions back and slice_regions off (the forked lowering inherits the
    patches), bufferization copies the region in and back in both versions, and
    sink_copies_into_branches moves the write-backs into the branches; the check, run
    in the pipeline's order, refuses them: the grid runs in order, right."""
    caplog.set_level(logging.DEBUG, _DRIVER)
    monkeypatch.setattr(
        _LOOPS,
        "_versioned",
        lambda ctx, grid_ids: [b for b in grid_ids if b in ctx.block_id_to_valid],
    )
    slices = importlib.import_module(
        "helion_mlir_backend._compiler.mlir_transforms.slice_regions"
    )
    monkeypatch.setattr(slices, "_rewire", lambda forall: False)
    kernel = compiled(rows_at, 1, 16)
    x, idx, want = _rows_at_args()
    out = torch.full((71, 40), -7.0)
    kernel(x, idx, out)
    assert torch.equal(out, want)
    (path,) = _path(caplog)
    assert path.startswith("the grid runs in order: ")


# --- rows split into disjoint ranges by an inner loop ------------------------------------


def row_halves(x: torch.Tensor) -> torch.Tensor:
    """Iteration ``p`` takes rows ``[p * half, half + p * (m - half))``: disjoint, but
    the rows are no grid index."""
    m = x.size(0)
    out = torch.empty_like(x)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, half + th.begin * (m - half)):
            out[tm, :] = x[tm, :] * 2.0
    return out


def row_halves_clamped(x: torch.Tensor) -> torch.Tensor:
    m = x.size(0)
    out = torch.empty_like(x)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(max(th.begin * half, 0), half + th.begin * (m - half)):
            out[tm, :] = x[tm, :] * 2.0
    return out


def row_halves_by_panels(x: torch.Tensor) -> torch.Tensor:
    """Two grid loops: the halves split the rows, the column tiles own the columns."""
    m = x.size(0)
    out = torch.empty_like(x)
    for th, tn in hl.tile([2, x.size(1)], block_size=[1, None]):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, half + th.begin * (m - half)):
            out[tm, tn] = x[tm, tn] * 2.0
    return out


def row_quarters(x: torch.Tensor) -> torch.Tensor:
    """Four iterations, ``m // 4`` rows each, the rest to the last one."""
    m = x.size(0)
    out = torch.empty_like(x)
    for tq in hl.tile(4, block_size=1):
        q = m // 4
        for tm in hl.tile(tq.begin * q, q + tq.begin * q + tq.begin // 3 * (m - 4 * q)):
            out[tm, :] = x[tm, :] * 2.0
    return out


def row_halves_overlapping(x: torch.Tensor) -> torch.Tensor:
    """The first half runs 32 rows into the second one: a race."""
    m = x.size(0)
    out = torch.empty_like(x)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, half + 32 + th.begin * (m - half - 32)):
            out[tm, :] = x[tm, :] * 2.0
    return out


def row_halves_to_the_end(x: torch.Tensor) -> torch.Tensor:
    """Both iterations run to the last row."""
    m = x.size(0)
    out = torch.empty_like(x)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, m):
            out[tm, :] = x[tm, :] * 2.0
    return out


def row_halves_shared_columns(x: torch.Tensor) -> torch.Tensor:
    """The column loop doesn't own the columns: its iterations store the same rows."""
    m = x.size(0)
    out = torch.zeros_like(x)
    for th, tc in hl.tile([2, 2], block_size=[1, 1]):
        half = m // 64 * 32
        for tm in hl.tile(th.begin * half, half + th.begin * (m - half)):
            out[tm, :] = x[tm, :] * 2.0 + tc.begin
    return out


def row_chunks(x: torch.Tensor) -> torch.Tensor:
    """Chunks of 32 rows, one per iteration of a grid of ``m // 32`` (a runtime
    trip count: the proof compares a symbolic iteration with the next one)."""
    m = x.size(0)
    out = torch.zeros_like(x)
    for tg in hl.tile(m // 32, block_size=1):
        for tm in hl.tile(tg.begin * 32, tg.begin * 32 + 32):
            out[tm, :] = x[tm, :] * 2.0
    return out


def row_chunks_overlapping(x: torch.Tensor) -> torch.Tensor:
    """Each chunk runs one row into the next one: a race."""
    m = x.size(0)
    out = torch.zeros_like(x)
    for tg in hl.tile(m // 32, block_size=1):
        for tm in hl.tile(tg.begin * 32, tg.begin * 32 + 33):
            out[tm, :] = x[tm, :] * 2.0
    return out


def _parallel_dims(text: str) -> list[int]:
    """The number of induction variables of each ``scf.forall``."""
    return [
        line.split("scf.forall (", 1)[1].split(")", 1)[0].count("%")
        for line in text.splitlines()
        if "scf.forall (" in line
    ]


@pytest.mark.parametrize(
    ("fn", "dims"),
    [
        (row_halves, [1]),
        (row_halves_clamped, [1]),
        (row_halves_by_panels, [2]),
        (row_quarters, [1]),
    ],
    ids=["halves", "clamped", "by-panels", "quarters"],
)
@pytest.mark.parametrize("block", [16, 32, 64])
def test_rows_split_by_inner_bounds_run_in_parallel(
    caplog: pytest.LogCaptureFixture, fn: object, dims: list[int], block: int
) -> None:
    """Ragged row counts, empty halves (m below 64) and tiles cut at a half's end
    (blocks of 64 rows over halves of 32 * k) included."""
    caplog.set_level(logging.DEBUG, _DRIVER)
    blocks = [block, 16] if fn is row_halves_by_panels else [block]
    kernel = compiled(fn, *blocks, static=False)
    assert _parallel_dims(str(generate_mlir(kernel, [torch.randn(100, 48)]))) == dims
    for m in (1, 31, 33, 100, 1025, 2048):
        x = torch.randn(m, 48)
        assert torch.equal(kernel(x), x * 2.0)
    assert set(_path(caplog)) == {"the grid runs in parallel"}


@pytest.mark.parametrize("block", [16, 32, 64])
def test_row_chunks_of_a_runtime_count_run_in_parallel(
    caplog: pytest.LogCaptureFixture, block: int
) -> None:
    """No chunk (m below 32), rows past the last chunk and tiles cut at a
    chunk's end (blocks of 64) included."""
    caplog.set_level(logging.DEBUG, _DRIVER)
    kernel = compiled(row_chunks, block, static=False)
    assert _parallel_dims(str(generate_mlir(kernel, [torch.randn(100, 48)]))) == [1]
    for m in (2, 31, 33, 100, 1025, 2048):
        x = torch.randn(m, 48)
        expected = torch.zeros_like(x)
        expected[: m // 32 * 32] = x[: m // 32 * 32] * 2.0
        assert torch.equal(kernel(x), expected)
    assert set(_path(caplog)) == {"the grid runs in parallel"}


@pytest.mark.parametrize(
    "m",
    [
        pytest.param(
            1,
            marks=pytest.mark.xfail(
                strict=True,
                reason="false refusal 'loop may start before the tensor start': a "
                "size-1 grid becomes an empty static loop, whose facts have high < low",
            ),
        )
    ],
)
def test_row_chunks_of_one_row(m: int) -> None:
    """Pinned: m = 1 (Helion specializes it) is refused (safe); flips when the
    facts of an empty static loop are fixed."""
    x = torch.randn(m, 48)
    assert torch.equal(compiled(row_chunks, 16, static=False)(x), torch.zeros_like(x))


@pytest.mark.parametrize(
    "fn",
    [
        row_halves_overlapping,
        row_halves_to_the_end,
        row_halves_shared_columns,
        row_chunks_overlapping,
    ],
    ids=["overlapping", "to-the-end", "shared-columns", "chunks-overlapping"],
)
def test_rows_not_shown_disjoint_stay_in_order(fn: object) -> None:
    kernel = compiled(fn, 16, static=False)
    assert _parallel_dims(str(generate_mlir(kernel, [torch.randn(100, 48)]))) == []


def row_halves_then_all_rows(x: torch.Tensor) -> torch.Tensor:
    """Two inner loops of one block size (one block id): the second one over all rows."""
    m = x.size(0)
    out = torch.zeros_like(x)
    block = hl.register_block_size(m)
    for th in hl.tile(2, block_size=1):
        half = m // 64 * 32
        for tm in hl.tile(
            th.begin * half, half + th.begin * (m - half), block_size=block
        ):
            out[tm, :] = x[tm, :] * 2.0
        for tm in hl.tile(0, m, block_size=block):
            out[tm, :] = out[tm, :] + 1.0
    return out


def test_loops_of_one_block_size_with_other_bounds_stay_in_order() -> None:
    kernel = compiled(row_halves_then_all_rows, 16, static=False)
    assert _parallel_dims(str(generate_mlir(kernel, [torch.randn(100, 48)]))) == []
