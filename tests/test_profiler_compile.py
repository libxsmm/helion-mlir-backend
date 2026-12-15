"""A kernel compiled while the PyTorch profiler runs is the same as without it:
its ``hl.specialize`` sizes stay static, so a store that needs them lowers.
(Helion suppresses guards while it traces under the profiler, so the sizes
aren't replaced in the shape environment then.)"""

from __future__ import annotations

import helion
import helion.language as hl
import torch

from helion_mlir_backend import generate_mlir
from helion_mlir_backend import lower_mlir


def _pairs(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out`` ``[M, C/2, 2]`` = ``x`` ``[M, C]`` + 1, stored through a reshape
    whose sizes come from ``hl.specialize``."""
    m, c = x.shape
    c = hl.specialize(c)
    hl.specialize(out.size(1))
    hl.specialize(out.size(2))
    for tm in hl.tile(m):
        out[tm, :, :] = (x[tm, :] + 1.0).reshape(tm, c // 2, 2)
    return out


def _kernel() -> helion.Kernel:
    return helion.kernel(
        _pairs,
        backend="mlir",
        static_shapes=False,
        config=helion.Config(block_sizes=[4]),
    )


def test_specialized_sizes_stay_static_under_the_profiler() -> None:
    x, out = torch.randn(10, 64), torch.zeros(10, 32, 2)
    plain = str(lower_mlir(_kernel(), [x, out]))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
        profiled = str(lower_mlir(_kernel(), [x, out]))
    # (Only in the lowered IR: the trace computes ``c // 2`` from constants.)
    assert profiled == plain


def _plus_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tm, tn in hl.tile(x.size()):
        out[tm, tn] = x[tm, tn] + 1.0
    return out


def test_runtime_sizes_stay_runtime_sizes_under_the_profiler() -> None:
    def kernel() -> helion.Kernel:
        return helion.kernel(
            _plus_one,
            backend="mlir",
            static_shapes=False,
            config=helion.Config(block_sizes=[4, 16]),
        )

    x = torch.randn(10, 48)
    plain = str(lower_mlir(kernel(), [x]))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
        profiled = str(lower_mlir(kernel(), [x]))
    assert profiled == plain
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]):
        generated = str(generate_mlir(kernel(), [x]))
    assert "tensor<?x?xf32>" in generated


def test_a_call_compiled_under_the_profiler_runs_and_is_recorded() -> None:
    kernel = _kernel()
    x, out = torch.randn(10, 64), torch.zeros(10, 32, 2)
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU], record_shapes=True
    ) as prof:
        with torch.profiler.record_function("after the compile"):
            got = kernel(x, out)
        torch.add(x, 1.0)
    assert torch.equal(got, (x + 1.0).view(10, 32, 2))
    names = {event.name for event in prof.events()}
    assert {"after the compile", "aten::add"} <= names
