"""The ``cpu_grid_schedule`` config key: ``dynamic`` gives the grid's worksharing
loops ``schedule(dynamic, nonmonotonic)`` and the same results bit for bit;
``static`` and no key leave the IR as it is; other values are refused.
"""

from __future__ import annotations

import hashlib

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from tests.harness import lower_opt_with_amx

from helion_mlir_backend import lower_mlir
from helion_mlir_backend._compiler import execution
from helion_mlir_backend._compiler.helion_transforms import grid_schedule
from helion_mlir_backend._compiler.mlir.support.errors import MLIRBackendError
from helion_mlir_backend._compiler.mlir_transforms import GRID_SCHEDULE_ATTR
from helion_mlir_backend._compiler.targets import get_target
from helion_mlir_backend.api import _compile

DYNAMIC = "schedule(dynamic, nonmonotonic)"


@pytest.fixture(autouse=True)
def _seed() -> None:
    torch.manual_seed(0)


# --- the transform on IR -----------------------------------------------------------


def _apply(source: str) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        schedule = grid_schedule()
        schedule.body.operations[0].apply(module.operation)
        module.operation.verify()
        return str(module)


def _loop(clauses: str = "", body: str = "", index: str = "%i") -> str:
    return f"""
    omp.wsloop {clauses} {{
      omp.loop_nest ({index}) : index = (%c0) to (%c64) step (%c1) {{
        memref.store %v, %m[{index}] : memref<64xf32>
        {body}
        omp.yield
      }}
    }}"""


def _module(region: str, schedule: str | None = "dynamic") -> str:
    attribute = "" if schedule is None else f'{GRID_SCHEDULE_ATTR} = "{schedule}"'
    return f"""
module attributes {{{attribute}}} {{
func.func @f(%m: memref<64xf32>, %v: f32) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c64 = arith.constant 64 : index
  omp.parallel {{
    {region}
    omp.terminator
  }}
  return
}}
}}"""


def test_dynamic_on_every_top_level_loop() -> None:
    out = _apply(_module(_loop() + _loop("nowait")))
    assert out.count(f"omp.wsloop {DYNAMIC}") == 1
    assert out.count(f"omp.wsloop nowait {DYNAMIC}") == 1


@pytest.mark.parametrize("schedule", [None, "static"])
def test_no_request_leaves_the_module(schedule: str | None) -> None:
    source = _module(_loop() + _loop("nowait"), schedule)
    with ir.Context():
        expected = str(ir.Module.parse(source))
    assert _apply(source) == expected


def test_scheduled_loop_is_left() -> None:
    out = _apply(_module(_loop("schedule(static = %c1 : index)")))
    assert DYNAMIC not in out and "schedule(static = %c1 : index)" in out


def test_nested_loop_is_left() -> None:
    # A worksharing loop in an iteration of another is not the grid's.
    inner = "omp.parallel {" + _loop(index="%j") + "\n omp.terminator\n }"
    out = _apply(_module(_loop(body=inner)))
    assert out.count("omp.wsloop {") == 1
    assert out.count(DYNAMIC) == 1


def test_unknown_request_fails() -> None:
    with pytest.raises(Exception, match="unknown grid schedule 'guided'"):
        _apply(_module(_loop(), "guided"))


# --- kernels -------------------------------------------------------------------------


def _kernel(fn: object, *blocks: int, **keys: object) -> helion.Kernel:
    return helion.kernel(
        fn,
        backend="mlir",
        static_shapes=True,
        config=helion.Config(block_sizes=list(blocks), **keys),
    )


def expert_panels(
    x: torch.Tensor, w: torch.Tensor, ntile: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A (expert, column panel) grid whose cells loop over their expert's row
    tiles, as many as ``ntile`` says: the work of a cell is read from a tensor."""
    n_exp, _, tm, kdim = x.shape
    for tile_e, tn in hl.tile([n_exp, w.size(2)], block_size=[1, 32]):
        e = tile_e.begin
        for i in hl.grid(ntile[e]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kdim):
                acc = torch.addmm(acc, x[e, i, :, tk], w[e, tk, tn])
            out[e, i, :, tn] = acc.to(out.dtype)
    return out


def ranges_plus_one(
    q: torch.Tensor, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A 1-D grid over ranges read from a tensor."""
    for r in hl.grid(q.size(0) - 1):
        for t in hl.tile(q[r], q[r + 1]):
            out[t] = x[t] + 1
    return out


def two_phases(q: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Two top-level loops: ranges read from a tensor, then a plain grid."""
    for r in hl.grid(q.size(0) - 1):
        for t in hl.tile(q[r], q[r + 1]):
            out[t] = x[t] * 2
    hl.barrier()
    for t in hl.tile(x.size(0)):
        out[t] = out[t] + 1
    return out


def _expert_args(
    counts: list[int], n: int = 80, k: int = 72, tm: int = 16
) -> list[torch.Tensor]:
    """``counts`` row tiles per expert; ragged panel (80 of 32) and K (72 of 32)."""
    n_exp, nt = len(counts), max(*counts, 1)
    x = torch.randn(n_exp, nt, tm, k).to(torch.bfloat16)
    w = torch.randn(n_exp, k, n).to(torch.bfloat16)
    ntile = torch.tensor(counts, dtype=torch.int32)
    out = torch.zeros(n_exp, nt, tm, n, dtype=torch.bfloat16)
    return [x, w, ntile, out]


def _expected_experts(args: list[torch.Tensor]) -> torch.Tensor:
    x, w, ntile, out = args
    want = out.clone()
    for e, count in enumerate(ntile.tolist()):
        for i in range(count):
            want[e, i] = (x[e, i].float() @ w[e].float()).to(out.dtype)
    return want


def _ranges(lengths: list[int]) -> list[torch.Tensor]:
    q = torch.tensor([0, *torch.tensor(lengths).cumsum(0).tolist()], dtype=torch.int32)
    total = int(q[-1])
    return [q, torch.randn(total), torch.zeros(total)]


def _run(fn: object, blocks: tuple[int, ...], args: list[torch.Tensor], **keys):
    fresh = [arg.clone() for arg in args]
    return _kernel(fn, *blocks, **keys)(*fresh)


# One hot expert, uneven, all busy, all but one empty, ragged counts.
EXPERT_COUNTS = [
    [5, 0, 0, 0, 0, 0, 0, 0],
    [3, 0, 1, 0, 0, 2, 0, 1],
    [1, 1, 1, 1, 1, 1, 1, 1],
    [0, 0, 0, 0, 0, 0, 0, 4],
    [2, 7, 0, 3, 1, 0, 5, 0],
]


@pytest.mark.parametrize("counts", EXPERT_COUNTS)
def test_expert_panels_same_bits(counts: list[int]) -> None:
    args = _expert_args(counts)
    static = _run(expert_panels, (32,), args)
    dynamic = _run(expert_panels, (32,), args, cpu_grid_schedule="dynamic")
    assert torch.equal(static, dynamic)
    torch.testing.assert_close(
        dynamic.float(), _expected_experts(args).float(), atol=0.1, rtol=0.02
    )


@pytest.mark.parametrize(
    "lengths", [[3, 0, 16, 16, 1, 4], [40, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 2], [0, 7]]
)
def test_ranges_same_bits(lengths: list[int]) -> None:
    args = _ranges(lengths)
    static = _run(ranges_plus_one, (8,), args)
    dynamic = _run(ranges_plus_one, (8,), args, cpu_grid_schedule="dynamic")
    assert torch.equal(static, dynamic)
    assert torch.equal(dynamic, args[1] + 1)


def test_two_top_level_loops() -> None:
    args = _ranges([9, 0, 33, 2, 17])
    kernel = _kernel(two_phases, 8, 8, cpu_grid_schedule="dynamic")
    lowered = str(lower_mlir(kernel, [arg.clone() for arg in args]))
    assert lowered.count("omp.wsloop") == lowered.count(DYNAMIC) == 2
    static = _run(two_phases, (8, 8), args)
    dynamic = _run(two_phases, (8, 8), args, cpu_grid_schedule="dynamic")
    assert torch.equal(static, dynamic)
    assert torch.equal(dynamic, args[1] * 2 + 1)


def test_dynamic_schedule_in_the_lowering() -> None:
    args = _expert_args([2, 0, 1, 0])
    lowered = str(
        lower_mlir(_kernel(expert_panels, 32, cpu_grid_schedule="dynamic"), args)
    )
    assert lowered.count("omp.wsloop") >= 1
    assert lowered.count("omp.wsloop") == lowered.count(DYNAMIC)


def test_dynamic_set_by_its_own_stage() -> None:
    """Every stage before ``grid_schedule`` sees the same IR with and without the
    key but for the module attribute; the stage adds the schedule."""
    args = _expert_args([2, 0, 1, 0])
    kernel = _kernel(expert_panels, 32, cpu_grid_schedule="dynamic")
    hf, config, env = _compile(kernel, args, None)
    with env:
        module = env.backend.generate_mlir(hf, config, env)
    get_target("cpu").configure(module, config)
    assert GRID_SCHEDULE_ATTR in str(module)
    lowered = lower_opt_with_amx(
        module, "expert_panels", lambda stage, _: "grid_schedule" in stage
    )
    assert lowered is not None
    before, after = lowered
    assert "omp.wsloop" in before and DYNAMIC not in before
    assert str(after).count("omp.wsloop") == str(after).count(DYNAMIC)


@pytest.mark.parametrize("fn", [expert_panels, two_phases])
def test_static_and_default_lower_identically(fn: object) -> None:
    args = _expert_args([2, 0, 1, 0]) if fn is expert_panels else _ranges([9, 0, 33])
    blocks = (32,) if fn is expert_panels else (8, 8)
    default = str(lower_mlir(_kernel(fn, *blocks), args))
    static = str(lower_mlir(_kernel(fn, *blocks, cpu_grid_schedule="static"), args))
    assert default == static
    assert "schedule(" not in default


@pytest.mark.parametrize("value", ["guided", "Dynamic", 1])
def test_unknown_value_is_refused(value: object) -> None:
    args = _ranges([3, 4])
    kernel = _kernel(ranges_plus_one, 8, cpu_grid_schedule=value)
    with pytest.raises(MLIRBackendError, match="cpu_grid_schedule"):
        lower_mlir(kernel, args)
    with pytest.raises(MLIRBackendError, match="cpu_grid_schedule"):
        kernel(*args)


def test_jit_cache_keys_differ_by_schedule(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(execution, "_JIT_CACHE", type(execution._JIT_CACHE)())
    args = _ranges([3, 0, 12])
    texts = []
    for value in ("static", "dynamic", "static"):
        kernel = _kernel(ranges_plus_one, 8, cpu_grid_schedule=value)
        hf, config, env = _compile(kernel, args, None)
        with env:
            module = env.backend.generate_mlir(hf, config, env)
        get_target("cpu").configure(module, config)
        texts.append(str(module))
        execution.compile_entry(
            module, "ranges_plus_one", target=get_target("cpu"), pipeline="opt"
        )
    assert texts[0] == texts[2] != texts[1]
    keys = {key[0] for key in execution._JIT_CACHE}
    assert len(execution._JIT_CACHE) == 2
    assert keys == {hashlib.sha256(text.encode()).hexdigest() for text in texts}
