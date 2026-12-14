"""``read_from_tiles``: reads of a tile taken from the tile, not from the tensor around it.

A tile ``T = extract_slice A[o]`` is updated and stored back, ``insert_slice ... into
A[o]``. Merging consecutive slices turns a slice of the tile, ``T[d]``, into a slice of
``A`` at ``o + d``, and a vector read of ``T[d]`` into a read of ``A`` there. The
elements are the same, but one-shot bufferization then sees reads of ``A`` after writes
into ``T``, whose buffer is ``A``'s, at offsets it doesn't compare: it gives the tile a
buffer of its own, with a copy in and back per iteration. An AMX accumulator updated one
block of rows at a time (``split_padded_contractions``) is such a tile, in every step of
the loop over K chunks, also where a branch then skips the product.

Only functions with an argument of runtime size are rewritten (``has_runtime_size``):
static kernels with an uneven last tile have the same copies.

Matched: an ``insert_slice`` into ``A`` and an earlier ``extract_slice`` of ``A`` in its
block, of the same offsets and static sizes, unit strides and the rank of ``A``. Between
the two, also in nested regions, ``extract_slice`` ops (static sizes, unit strides) and
in-bounds minor-identity ``vector.transfer_read`` ops of ``A`` that start a constant
offset from ``T``'s and end inside it read the tile instead: its latest value made by
inserts at constant offsets, if none of these wrote what is read. Reads after another
kind of write into the tile, and reads at offsets not known to be constants from
``T``'s, stay."""

from itertools import starmap
from typing import NamedTuple

from mlir import ir
from mlir.dialects import arith
from mlir.dialects import ext
from mlir.dialects import tensor
from mlir.dialects import transform
from mlir.dialects import vector
from mlir.dialects.transform import DiagnosedSilenceableFailure

from .dialect import HelionTransformDialect
from .dialect import transform_op
from .slice_regions import same_offset
from .slice_regions import slice_parts
from .utils import destination_operand
from .utils import has_runtime_size
from .utils import int_constant


class _Box(NamedTuple):
    """The elements of a tile from ``offsets``, of ``sizes``."""

    offsets: list[int]
    sizes: list[int]

    def overlaps(self, other: "_Box") -> bool:
        return all(
            a < b + n and b < a + m for a, m, b, n in zip(*self, *other, strict=True)
        )


class _Tile(NamedTuple):
    """The tile's value at a point of the block, and what was written into it."""

    value: ir.Value
    written: tuple[_Box, ...]


def _constant_offset(offset: object) -> int | None:
    return offset if isinstance(offset, int) else int_constant(offset)


def _distance(offset: object, base: object) -> int | None:
    """``offset - base`` if it is a known constant: of equal values, constants, or an
    ``affine.apply`` adding a constant to ``base``."""
    if same_offset(offset, base):
        return 0
    constants = _constant_offset(offset), _constant_offset(base)
    if None not in constants:
        return constants[0] - constants[1]
    if constants[1] == 0 or not isinstance(offset, ir.OpResult):
        return None
    apply = offset.owner.operation
    if apply.name != "affine.apply" or list(apply.operands) != [base]:
        return None
    added = ir.AffineMapAttr(apply.attributes["map"]).value.results[0]
    if not isinstance(added, ir.AffineAddExpr):
        return None
    added = ir.AffineAddExpr(added)
    if isinstance(added.lhs, (ir.AffineDimExpr, ir.AffineSymbolExpr)) and isinstance(
        added.rhs, ir.AffineConstantExpr
    ):
        return added.rhs.value
    return None


def _box(offsets: list, sizes: list, origin: list, shape: list[int]) -> _Box | None:
    """The part of a tile at ``origin``, of ``shape``, that ``offsets`` and ``sizes``
    of the tensor around it are; ``None`` if they aren't known to be one."""
    if any(not isinstance(size, int) for size in sizes):
        return None
    starts = list(starmap(_distance, zip(offsets, origin, strict=True)))
    if any(
        start is None or start < 0 or start + size > extent
        for start, size, extent in zip(starts, sizes, shape, strict=True)
    ):
        return None
    return _Box(starts, sizes)


def _unit_slice(op: ir.Operation, operands: int) -> tuple[list, list] | None:
    """Offsets and sizes of a slice of unit strides that keeps the rank."""
    offsets, sizes, strides = slice_parts(op, operands)
    small, large = (op.results[0], op.operands[0])
    if op.name == "tensor.insert_slice":
        small, large = op.operands[0], op.results[0]
    ranks = (ir.RankedTensorType(v.type).rank for v in (small, large))
    if any(stride != 1 for stride in strides) or len(set(ranks)) != 1:
        return None
    return offsets, sizes


def _read_box(read: vector.TransferReadOp, origin: list, shape: list) -> _Box | None:
    """The part of the tile that ``read``, of the tensor around it, reads."""
    rank = len(shape)
    read_map = ir.AffineMapAttr(read.operation.attributes["permutation_map"]).value
    sizes = list(ir.VectorType(read.result.type).shape)
    in_bounds = read.operation.attributes["in_bounds"]
    if (
        read.mask is not None
        or len(sizes) > rank
        or read_map != ir.AffineMap.get_minor_identity(rank, len(sizes))
        or not all(ir.BoolAttr(b).value for b in in_bounds)
    ):
        return None
    sizes = [1] * (rank - len(sizes)) + sizes
    return _box(list(read.indices), sizes, origin, shape)


def _index(value: int) -> ir.Value:
    return arith.ConstantOp(ir.IndexType.get(), value).result


class _Rebase:
    """The rewrite of the ops between a tile's slice and its store."""

    def __init__(self, around: ir.Value, origin: list, shape: list[int]) -> None:
        self.around, self.origin, self.shape = around, origin, shape

    def read(self, op: ir.Operation, tile: _Tile) -> None:
        """Let ``op`` read ``tile``, if it reads a part of it from the tensor around."""
        if op.name == "tensor.extract_slice" and op.operands[0] == self.around:
            parts = _unit_slice(op, 1)
            box = parts and _box(*parts, self.origin, self.shape)
        elif op.name == "vector.transfer_read" and op.operands[0] == self.around:
            box = _read_box(op.opview, self.origin, self.shape)
        else:
            return
        if box is None or any(box.overlaps(written) for written in tile.written):
            return
        with ir.InsertionPoint(op), op.location:
            if op.name == "vector.transfer_read":
                op.operands[0] = tile.value
                for at, start in enumerate(box.offsets, 1):
                    op.operands[at] = _index(start)
                return
            new = tensor.ExtractSliceOp(
                op.results[0].type,
                tile.value,
                [],
                [],
                [],
                box.offsets,
                box.sizes,
                [1] * len(box.sizes),
            )
        op.results[0].replace_all_uses_with(new.result)
        op.erase()

    def ops(self, ops: list[ir.Operation], tile: _Tile | None) -> None:
        """Rewrite ``ops``, in order in one block, from the tile's value ``tile`` on."""
        for op in ops:
            if tile is None:
                return
            for region in op.regions:
                for block in region.blocks:
                    self.ops([o.operation for o in block.operations], tile)
            at = destination_operand(op)
            if at is not None and op.operands[at] == tile.value:
                tile = self._after(op, tile)
            else:
                self.read(op, tile)

    def _after(self, op: ir.Operation, tile: _Tile) -> _Tile | None:
        """The tile after ``op`` wrote into it; ``None`` if it's unknown where."""
        if op.name != "tensor.insert_slice":
            return None
        parts = _unit_slice(op, 2)
        box = parts and _box(*parts, [0] * len(self.shape), self.shape)
        return box and _Tile(op.results[0], (*tile.written, box))


def _rewrite(store: ir.Operation) -> None:
    """Rewrite the reads between ``store`` and the slice it stores back, if any."""
    parts = _unit_slice(store, 2)
    if parts is None or any(not isinstance(size, int) for size in parts[1]):
        return
    offsets, sizes = parts
    around = store.operands[1]
    between: list[ir.Operation] = []
    tile = None
    for op in (o.operation for o in store.block.operations):
        if op == store:
            break
        if tile is not None:
            between.append(op)
        elif op.name == "tensor.extract_slice" and op.operands[0] == around:
            found = _unit_slice(op, 1)
            if (
                found is not None
                and found[1] == sizes
                and all(map(same_offset, found[0], offsets))
            ):
                tile = op.results[0]
    if tile is not None:
        _Rebase(around, offsets, sizes).ops(between, _Tile(tile, ()))


@transform_op(modifies_payload=True)
class ReadFromTilesOp(HelionTransformDialect.Operation, name="read_from_tiles"):
    """Let reads of tiles stored back read the tile (see the module docstring)."""

    target: ext.Operand[transform.AnyOpType]

    @staticmethod
    def run(
        op: "ReadFromTilesOp",
        _rewriter: transform.TransformRewriter,
        _results: transform.TransformResults,
        state: transform.TransformState,
    ) -> DiagnosedSilenceableFailure:
        for function in state.get_payload_ops(op.target):
            if not has_runtime_size(function.operation):
                continue
            stores: list[ir.Operation] = []

            def collect(visited: ir.Operation, found: list = stores) -> ir.WalkResult:
                if visited.name == "tensor.insert_slice":
                    found.append(visited)
                return ir.WalkResult.ADVANCE

            function.operation.walk(collect)
            for store in stores:
                _rewrite(store)
        return DiagnosedSilenceableFailure.Success


def read_from_tiles(target: ir.Value) -> ReadFromTilesOp:
    """snake_case wrapper to create a ReadFromTilesOp."""
    return ReadFromTilesOp(target=target)
