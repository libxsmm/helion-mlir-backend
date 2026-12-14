"""``merge_parallel_regions``: consecutive parallel loops of a function with a runtime
size run in one parallel region with a barrier between them. Anything between two
regions that could read what a loop wrote, clauses, and static sizes leave them apart.
"""

from __future__ import annotations

import re

import helion
import helion.language as hl
from mlir import ir
import pytest
import torch

from helion_mlir_backend._compiler.helion_transforms import merge_parallel_regions
from helion_mlir_backend._compiler.helion_transforms import nowait_final_loops
from helion_mlir_backend._compiler.helion_transforms import serial_single_iterations


def _apply(source: str, *schedules) -> str:
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(source)
        for make in schedules or (merge_parallel_regions,):
            schedule = make()
            schedule.body.operations[0].apply(module.operation)
            module.operation.verify()
        return str(module)


def _region(upper: str, index: int, clauses: str = "", loop: str = "") -> str:
    """A parallel loop over ``upper`` that stores its number."""
    return f"""
  omp.parallel {clauses} {{
    omp.wsloop {loop} {{
      omp.loop_nest (%i) : index = (%c0) to ({upper}) step (%c1) {{
        memref.store %v{index}, %m[%i] : memref<?xf32>
        omp.yield
      }}
    }}
    omp.terminator
  }}"""


def _function(*parts: str) -> str:
    return f"""
func.func @f(%m: memref<?xf32>, %s: memref<?xindex>) {{
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c8 = arith.constant 8 : index
  %v0 = arith.constant 0.0 : f32
  %v1 = arith.constant 1.0 : f32
  %v2 = arith.constant 2.0 : f32
  %d = memref.dim %m, %c0 : memref<?xf32>
  {"".join(parts)}
  return
}}"""


def _regions(text: str) -> list[int]:
    """The number of loops of each parallel region, in order."""
    return [part.count("omp.wsloop") for part in text.split("omp.parallel")[1:]]


def test_loops_of_a_run_share_a_region_in_order() -> None:
    parts = [_region("%d", i) for i in range(3)]
    out = _apply(_function(*parts), merge_parallel_regions, nowait_final_loops)
    assert _regions(out) == [3]
    stores = re.findall(r"memref\.store (%\w+),", out)
    assert len(set(stores)) == 3 and stores == sorted(stores)
    # Barriers between the loops; the last one's is the region's join.
    *before, last = out.split("omp.wsloop")[1:]
    assert last.lstrip().startswith("nowait")
    assert not any(loop.lstrip().startswith("nowait") for loop in before)


def test_sizes_between_regions_move_up() -> None:
    sizes = """
  %e = memref.dim %s, %c0 : memref<?xindex>
  %h = affine.apply affine_map<(x) -> (x ceildiv 2)>(%e)
  %k = arith.maxsi %h, %c2 : index"""
    out = _apply(_function(_region("%d", 0), sizes, _region("%k", 1)))
    assert _regions(out) == [2]
    assert "arith.maxsi" in out.split("omp.parallel")[0]


@pytest.mark.parametrize("second", ["%d", "%c2"])
def test_one_runtime_size_is_enough(second: str) -> None:
    assert _regions(_apply(_function(_region("%c8", 0), _region(second, 1)))) == [2]


def test_static_functions_left() -> None:
    source = _function(_region("%c8", 0), _region("%c2", 1)).replace("<?x", "<8x")
    assert _regions(_apply(source)) == [1, 1]


@pytest.mark.parametrize(
    "between",
    [
        # What the first loop may have written: a bound, or any value read.
        "%n = memref.load %s[%c0] : memref<?xindex>",
        "memref.store %v2, %m[%c0] : memref<?xf32>",
        "%b = memref.alloc() : memref<8xf32>",
        "func.call @g() : () -> ()",
        "scf.if %t { memref.store %v2, %m[%c0] : memref<?xf32> }",
    ],
)
def test_memory_between_regions_keeps_them_apart(between: str) -> None:
    upper = "%n" if between.startswith("%n") else "%d"
    cond = "%t = arith.cmpi sgt, %d, %c2 : index\n  "
    source = _function(_region("%d", 0), cond + between, _region(upper, 1))
    source = source.replace("func.func @f", "func.func private @g()\nfunc.func @f")
    assert _regions(_apply(source)) == [1, 1]


def test_a_run_ends_at_the_first_other_op() -> None:
    load = "%n = memref.load %s[%c0] : memref<?xindex>"
    parts = (_region("%d", 0), _region("%d", 1), load, _region("%n", 2))
    assert _regions(_apply(_function(*parts))) == [2, 1]


@pytest.mark.parametrize(
    "other",
    [
        {"clauses": "num_threads(%c2 : index)"},
        {"loop": "nowait"},
        {"loop": "schedule(dynamic)"},
    ],
)
def test_clauses_left(other: dict[str, str]) -> None:
    out = _apply(_function(_region("%d", 0), _region("%d", 1, **other)))
    assert _regions(out) == [1, 1]


def test_one_serial_copy_of_the_run() -> None:
    """All loops of one iteration: the run's bodies one after the other, without
    threads; more in any loop: the region."""
    half = "%h = affine.apply affine_map<(x) -> (x ceildiv 2)>(%d)"
    source = _function(_region("%d", 0), half, _region("%h", 1))
    out = _apply(source, merge_parallel_regions, serial_single_iterations)
    then, other = out.split("} else {")
    assert out.count("scf.if") == 1 and _regions(then) == [2]
    assert "arith.ori" in then
    assert other.count("scf.for") == 2 and "omp." not in other


def test_no_serial_copy_if_a_loop_always_has_more() -> None:
    source = _function(_region("%d", 0), _region("%c8", 1))
    out = _apply(source, merge_parallel_regions, serial_single_iterations)
    assert "scf.if" not in out and _regions(out) == [2]


@helion.kernel(
    backend="mlir", static_shapes=False, config=helion.Config(block_sizes=[16])
)
def reversed_sums(
    x: torch.Tensor,
    back: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
) -> None:
    """Each phase reads what other threads wrote in the one before."""
    m, n = x.shape
    n = hl.specialize(n)
    for i in hl.grid(m):
        # Uneven: the first rows, which the next phase reads last, take longest.
        s = hl.zeros([], dtype=torch.float32)
        for _ in hl.grid(1 + (m - i) // 4):
            for tn in hl.tile(n):
                s = s + x[i, tn].sum()
        a[i] = s / (1 + (m - i) // 4)
    hl.barrier()
    for j in hl.grid(m):
        b[j] = a[back[j]] + 1.0
    hl.barrier()
    for k in hl.grid(m):
        c[k] = b[back[k]] * 2.0


@pytest.mark.parametrize("m", [1, 2, 3, 64, 257])
def test_phases_see_all_of_the_previous_one(m: int) -> None:
    """Over and over with fresh values: a phase that started before every thread had
    finished the one before would read the last call's."""
    n = 64
    back = torch.arange(m - 1, -1, -1)
    out = [torch.full((m,), -1.0) for _ in range(3)]
    for call in range(60):
        x = torch.randint(-4, 5, (m, n)).float() + call
        reversed_sums(x, back, *out)
        assert torch.equal(out[0], x.sum(1))
        assert torch.equal(out[2], (x.sum(1) + 1.0) * 2.0)
