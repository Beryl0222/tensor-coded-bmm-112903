"""聚合端：逐块接收分片、登记删除/矛盾，并兑现恢复保证。

设计要点：

* 每个批项独立维护，一个批项无法批准不影响其他已闭合批项继续可用。
* 分片按 (row_offset, rows) 行跨度分桶，同跨度不同工作端必须边界一致，
  否则报 :class:`BoundaryShapeError` 并给出涉及的行块。
* 同一工作端对同一行跨度给出互相矛盾的回收值时，双方都登记为矛盾证据，
  该工作端按已知删除处理（同时保留原值参与复核上报）。
* 早期 :meth:`Aggregator.region_status` 只报告当前证据能恢复到什么程度；
  :meth:`Aggregator.read_region` 正式读取，默认要求兑现登记的全部容错名额，
  证据不足时拒绝，避免把“看似能还原”的矩阵提前发布。
* 解码临时数组全部走 :class:`Workspace` 记账，大批处理按行跨度流式落地。
* 多项式系数 j 对应第 j 个物理行块，因此每个行跨度恢复出的第 j 个系数，
  正好是输出矩阵第 j 块同一相对行位置的那一行；逐跨度流式拼接即可，
  不需要物化整个编码矩阵。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

import numpy as np

from coded_bmm.contract import Contract, ContractError
from coded_bmm.decoder import DecodeConflict, DecodedRows, decode_rows
from coded_bmm.field import Field
from coded_bmm.piece import Piece
from coded_bmm.workspace import Workspace


class ToleranceNotMet(RuntimeError):
    """正式读取时现有证据不足以兑现登记的删除+错误名额。"""


class SignedOverflow(OverflowError):
    """真实累加绝对值超出登记容量，模域绕回值不得解释为带符号结果。"""


class BoundaryShapeError(ContractError):
    """行跨度边界或形状与合同/同区域其他分片不一致。"""

    def __init__(self, message: str, *, item_id: str,
                 row_offsets: tuple[int, ...], workers: tuple[str, ...]):
        super().__init__(message)
        self.item_id = item_id
        self.row_offsets = tuple(sorted(set(row_offsets)))
        self.workers = tuple(sorted(set(workers)))


@dataclass(frozen=True)
class RegionReceipt:
    """一个行跨度的批准凭证与可复算来源。"""

    item_id: str
    row_offset: int
    rows: int
    status: str                          # approved | recoverable | insufficient
    guarantee: str                       # formal-tolerance | degraded-interpolation
    mode: str | None                     # erasure-interpolation | error-corrected
    good_workers: tuple[str, ...]
    erasures: tuple[str, ...]
    corrected_workers: frozenset[str]
    conflicting_workers: tuple[str, ...]
    unknown_errors: int
    conflicts: tuple[str, ...]


@dataclass
class _Chunk:
    row_offset: int
    rows: int
    pieces: dict[str, Piece] = field(default_factory=dict)
    duplicate_values: dict[str, list[np.ndarray]] = field(default_factory=dict)
    conflicts: list[str] = field(default_factory=list)
    receipt: RegionReceipt | None = None
    decoded: DecodedRows | None = None


class Aggregator:
    """按合同接收回收分片并逐区域恢复。"""

    def __init__(self, contract: Contract, workspace: Workspace,
                 decode_rows_limit: int | None = None):
        self.contract = contract
        self.fld: Field = contract.field
        self.workspace = workspace
        # 单段解码行数上限：None 表示整个行跨度一次解码
        self.decode_rows_limit = decode_rows_limit
        self._chunks: dict[str, dict[int, _Chunk]] = {
            item_id: {} for item_id in contract.items
        }
        # 权重身份不符等同于该工作端在本批项上永久不可用
        self._wrong_weights: dict[str, set[str]] = {
            item_id: set() for item_id in contract.items
        }

    # ---------------------------------------------------------------- 接收
    def ingest(self, piece: Piece, *, verify_identity: bool = True) -> None:
        """登记一个分片，完成身份、批身份、权重、边界与矛盾核验。"""
        item = self._item(piece.item_id)
        if piece.worker not in self.contract.points:
            raise ContractError(
                f"批项 {item.item_id} 收到未知工作端 {piece.worker} 的分片"
            )
        if piece.point != self.contract.point_of(piece.worker):
            raise BoundaryShapeError(
                f"工作端 {piece.worker} 上报域点 {piece.point} 与合同不符",
                item_id=item.item_id,
                row_offsets=(piece.row_offset,),
                workers=(piece.worker,),
            )
        if verify_identity and piece.recompute_identity() != piece.identity:
            raise ContractError(
                f"批项 {item.item_id} 工作端 {piece.worker} 的分片身份核验失败"
            )
        if piece.weight_id != item.weight_id:
            # wrong-weights：引用了其他权重，按已声明永久不可用计入删除
            self._wrong_weights[item.item_id].add(piece.worker)
            return
        self._check_shape(item.item_id, piece)
        bucket = self._chunks[item.item_id]
        chunk = bucket.get(piece.row_offset)
        if chunk is None:
            chunk = _Chunk(row_offset=piece.row_offset, rows=piece.rows)
            bucket[piece.row_offset] = chunk
        elif chunk.rows != piece.rows:
            raise BoundaryShapeError(
                f"批项 {item.item_id} 行跨度 {piece.row_offset} 边界不一致："
                f"已登记 {chunk.rows} 行，新分片 {piece.rows} 行",
                item_id=item.item_id,
                row_offsets=(piece.row_offset,),
                workers=(piece.worker, *chunk.pieces.keys()),
            )
        existing = chunk.pieces.get(piece.worker)
        if existing is not None:
            if np.array_equal(existing.residues, piece.residues):
                return  # 幂等重发
            # 互相矛盾的回收结果：双方留证，该工作端转已知删除
            chunk.duplicate_values.setdefault(piece.worker, []).append(
                existing.residues.copy()
            )
            chunk.duplicate_values[piece.worker].append(piece.residues.copy())
            chunk.conflicts.append(
                f"工作端 {piece.worker} 在行块偏移 {piece.row_offset} "
                "上报了互相矛盾的回收结果"
            )
        else:
            chunk.pieces[piece.worker] = piece

    def mark_missing(self, item_id: str, worker: str) -> None:
        """显式登记永久不可用工作端（计入删除名额）。"""
        self._item(item_id)
        if worker not in self.contract.points:
            raise ContractError(f"未知工作端：{worker}")
        self._wrong_weights[item_id].add(worker)

    # ---------------------------------------------------------------- 状态
    def region_status(self, item_id: str, row_offset: int) -> RegionReceipt:
        """不发布结果，只说明当前证据下该区域可恢复到什么程度。"""
        item = self._item(item_id)
        chunk = self._require_chunk(item_id, row_offset)
        good, erasures, _conflicts = self._evidence(item_id, chunk)
        u, n = len(good), self.contract.worker_count
        r, e_max, s_max = (
            self.contract.row_parts,
            self.contract.max_errors,
            self.contract.max_erasures,
        )
        declared_s = n - u
        if u >= r + 2 * e_max and declared_s <= s_max:
            status = "approved"
        elif u >= r:
            status = "recoverable"
        else:
            status = "insufficient"
        return RegionReceipt(
            item_id=item_id,
            row_offset=row_offset,
            rows=chunk.rows,
            status=status,
            guarantee="formal-tolerance" if status == "approved"
            else "degraded-interpolation",
            mode=None,
            good_workers=tuple(sorted(good)),
            erasures=tuple(sorted(erasures)),
            corrected_workers=frozenset(),
            conflicting_workers=tuple(sorted(chunk.duplicate_values)),
            unknown_errors=0,
            conflicts=tuple(chunk.conflicts),
        )

    def item_status(self, item_id: str) -> dict[str, RegionReceipt]:
        """该批项全部已登记行跨度的状态快照。"""
        self._item(item_id)
        return {
            str(offset): self.region_status(item_id, offset)
            for offset in sorted(self._chunks[item_id])
        }

    # ---------------------------------------------------------------- 读取
    def read_region(self, item_id: str, row_offset: int, *,
                    allow_degraded: bool = False,
                    decode_rows_limit: int | None = None) -> DecodedRows:
        """正式解码一个行跨度并返回域元素系数（r 组，每组 chunk.rows 行）。

        ``decode_rows_limit`` 限制单次 BW/插值处理的行数：大块会被切成
        若干行段依次解码，工作区记账只与行段大小相关，不随总行数膨胀。
        """
        item = self._item(item_id)
        chunk = self._require_chunk(item_id, row_offset)
        good, erasures, _conflicts = self._evidence(item_id, chunk)
        u, n = len(good), self.contract.worker_count
        r, e_max, s_max = (
            self.contract.row_parts,
            self.contract.max_errors,
            self.contract.max_erasures,
        )
        declared_s = n - u
        formal_possible = u >= r + 2 * e_max and declared_s <= s_max
        if not formal_possible and not allow_degraded:
            raise ToleranceNotMet(
                f"批项 {item_id} 行块偏移 {row_offset}：可用分片 {u} 个、"
                f"声明删除 {declared_s} 个，尚不能兑现 "
                f"{s_max} 删除+{e_max} 错误的登记名额"
            )
        if u < r:
            raise ToleranceNotMet(
                f"批项 {item_id} 行块偏移 {row_offset}：可用分片 {u} "
                f"个少于行块数 {r}，无法恢复"
            )

        names = list(self.contract.points.keys())
        points = self.contract.point_array(names)
        full_values = np.zeros(
            (n, chunk.rows, item.cols_right), dtype=np.int64,
        )
        erasure_values = {
            name: dup[-1] for name, dup in chunk.duplicate_values.items()
        }
        for i, name in enumerate(names):
            piece = chunk.pieces.get(name)
            if piece is not None:
                full_values[i] = piece.residues

        # 按行段流式解码：每段单独记账，段结束即释放，工作区不随总行数膨胀
        limit = decode_rows_limit or self.decode_rows_limit or chunk.rows
        coeffs_out = np.zeros(
            (r, chunk.rows, item.cols_right), dtype=np.int64,
        )
        corrected_workers: set[str] = set()
        unknown_errors = 0
        mode = "erasure-interpolation"
        for seg_start in range(0, chunk.rows, limit):
            seg_end = min(seg_start + limit, chunk.rows)
            values = full_values[:, seg_start:seg_end, :]
            seg_erasure = {
                name: val[seg_start:seg_end]
                for name, val in erasure_values.items()
            }
            cells = values.size + sum(v.size for v in seg_erasure.values())
            self.workspace.charge(cells)
            try:
                decoded = decode_rows(
                    self.fld, names, points, values, set(erasures), r,
                    e_max if formal_possible else 0,
                    row_offset + seg_start,
                    erasure_values=seg_erasure,
                )
            finally:
                self.workspace.release(cells)
            coeffs_out[:, seg_start:seg_end, :] = decoded.coeffs
            corrected_workers |= set(decoded.corrected_workers)
            unknown_errors += decoded.unknown_errors
            if decoded.mode == "error-corrected":
                mode = "error-corrected"

        # 补齐行是域零，不交付：最后一个物理块中超出真实行数的相对行置零，
        # 这样任何工作端在补齐位置上的偏差都不会被解释成结果
        chunk_rows = chunk.rows
        last_block_rows = item.rows - (r - 1) * chunk_rows
        if 0 < last_block_rows < chunk_rows:
            coeffs_out[r - 1, last_block_rows:, :] = 0

        guarantee = "formal-tolerance" if formal_possible \
            else "degraded-interpolation"
        receipt = RegionReceipt(
            item_id=item_id,
            row_offset=row_offset,
            rows=chunk.rows,
            status="approved",
            guarantee=guarantee,
            mode=mode,
            good_workers=tuple(sorted(good)),
            erasures=tuple(sorted(erasures)),
            corrected_workers=frozenset(corrected_workers),
            conflicting_workers=tuple(sorted(chunk.duplicate_values)),
            unknown_errors=unknown_errors,
            conflicts=tuple(chunk.conflicts),
        )
        chunk.receipt = receipt
        chunk.decoded = DecodedRows(
            coeffs=coeffs_out,
            corrected_workers=frozenset(corrected_workers),
            unknown_errors=unknown_errors,
            erasures=tuple(sorted(erasures)),
            mode=mode,
            row_offset=row_offset,
        )
        return chunk.decoded

    def stream_item(self, item_id: str, *,
                    allow_degraded: bool = False) -> Iterator[DecodedRows]:
        """按登记顺序逐行跨度流式解码，调用方不必持有完整原矩阵。"""
        self._item(item_id)
        for offset in sorted(self._chunks[item_id]):
            yield self.read_region(item_id, offset,
                                   allow_degraded=allow_degraded)

    def recover_signed(self, item_id: str, *,
                       allow_degraded: bool = False) -> np.ndarray:
        """恢复完整带符号整数累加矩阵并丢弃补齐行。

        每个行跨度对应一个物理块：第 k 个解码区域的 ``coeffs`` 形状为
        (r, chunk_rows, cols)，其中仅 ``coeffs[k]`` 非零，保存第 k 个
        物理块的 chunk_rows 个相对行。因此块 k 的第 rel 行即输出绝对行
        ``k*chunk_rows + rel``。逐跨度流式解码，全程只持有一个跨度的
        产物，不物化整个编码矩阵。
        """
        item = self._item(item_id)
        r = self.contract.row_parts
        decoded_chunks = list(self.stream_item(
            item_id, allow_degraded=allow_degraded,
        ))
        chunk_rows = decoded_chunks[0].coeffs.shape[1]
        total = r * chunk_rows
        assembled = np.empty((total, item.cols_right), dtype=np.int64)
        for k, decoded in enumerate(decoded_chunks):
            for rel in range(chunk_rows):
                assembled[k * chunk_rows + rel] = signed_residues(
                    decoded.coeffs[k, rel:rel + 1], item.bound, self.fld.p,
                )[0]
        return assembled[: item.rows]

    def receipts(self, item_id: str) -> list[RegionReceipt]:
        return [
            self._chunks[item_id][off].receipt
            for off in sorted(self._chunks[item_id])
            if self._chunks[item_id][off].receipt is not None
        ]

    # ---------------------------------------------------------------- 内部
    def _evidence(self, item_id: str, chunk: _Chunk):
        declared = set(self._wrong_weights[item_id])
        conflicted = set(chunk.duplicate_values)
        good = set(chunk.pieces) - conflicted - declared
        erasures = set(self.contract.points) - good
        return good, erasures, conflicted

    def _item(self, item_id: str):
        return self.contract.item(item_id)

    def _require_chunk(self, item_id: str, row_offset: int) -> _Chunk:
        try:
            return self._chunks[item_id][row_offset]
        except KeyError:
            raise ContractError(
                f"批项 {item_id} 尚未登记行块偏移 {row_offset} 的分片"
            ) from None

    def _check_shape(self, item_id: str, piece: Piece) -> None:
        item = self.contract.item(item_id)
        total = self.contract.row_parts * (
            item.rows // self.contract.row_parts
        )
        if piece.rows <= 0 or piece.row_offset < 0:
            raise BoundaryShapeError(
                f"批项 {item_id} 分片行跨度非法",
                item_id=item_id,
                row_offsets=(piece.row_offset,),
                workers=(piece.worker,),
            )
        if piece.row_offset + piece.rows > total:
            raise BoundaryShapeError(
                f"批项 {item_id} 分片越界：偏移 {piece.row_offset} + "
                f"{piece.rows} 超过 {total}",
                item_id=item_id,
                row_offsets=(piece.row_offset,),
                workers=(piece.worker,),
            )
        # 行跨度必须与同批项的块边界对齐：偏移是跨度的整数倍，
        # 且跨度不超过一个物理块的行数
        block_rows = item.rows // self.contract.row_parts
        if piece.row_offset % max(piece.rows, 1) != 0 or piece.rows > block_rows:
            raise BoundaryShapeError(
                f"批项 {item_id} 分片偏移 {piece.row_offset} 与跨度 "
                f"{piece.rows} 未对齐块边界（块高 {block_rows}）",
                item_id=item_id,
                row_offsets=(piece.row_offset,),
                workers=(piece.worker,),
            )
        if piece.residues.shape != (piece.rows, item.cols_right):
            raise BoundaryShapeError(
                f"批项 {item_id} 分片形状 {piece.residues.shape} 与合同 "
                f"{(piece.rows, item.cols_right)} 不符",
                item_id=item_id,
                row_offsets=(piece.row_offset,),
                workers=(piece.worker,),
            )
        if np.any(piece.residues < 0) or np.any(piece.residues >= self.fld.p):
            raise BoundaryShapeError(
                f"批项 {item_id} 分片含非域元素",
                item_id=item_id,
                row_offsets=(piece.row_offset,),
                workers=(piece.worker,),
            )


def signed_residues(residues: np.ndarray, bound: int, modulus: int) -> np.ndarray:
    """把模域代表元映射回带符号整数累加。

    合同已证明真实累加满足 |s| <= bound 且 2*bound+1 <= p，因此代表元
    r > (p-1)/2 唯一对应 r - p（负数）。任何结果超出 bound 都说明发生了
    合同外的绕回，显式报错，绝不把绕回值解释成负数。
    """
    residues = np.asarray(residues, dtype=np.int64)
    if np.any(residues >= modulus) or np.any(residues < 0):
        raise SignedOverflow("发现非模域代表元，无法映射带符号整数")
    signed = np.where(residues > (modulus - 1) // 2,
                      residues - modulus, residues).astype(np.int64)
    if np.any(np.abs(signed) > bound):
        raise SignedOverflow(
            f"带符号累加绝对值超过登记界 {bound}，"
            "拒绝把模域绕回值解释为结果"
        )
    return signed
