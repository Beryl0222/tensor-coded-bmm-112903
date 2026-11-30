"""调度端行块编码与工作端模域整数 BMM。

左矩阵按 ``row_parts`` 切成等高连续块（不整除时由调度端补域零行，补齐行
不交付）。第 j 块对应多项式的 x^j 系数；工作端 w 在域点 alpha_w 上把各块
加权求和，再与平移后的权重矩阵做模域矩阵乘。工作端全程只看到编码块与
权重，累加输出分片，不持有原始全量批。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Iterator, Sequence

import numpy as np

from coded_bmm.contract import Contract, ContractError, ItemContract
from coded_bmm.field import Field
from coded_bmm.piece import Piece, piece_identity


def _active_mask(active_columns: np.ndarray | Sequence[bool] | None,
                 cols_left: int) -> np.ndarray:
    if active_columns is None:
        return np.ones(cols_left, dtype=bool)
    mask = np.asarray(active_columns, dtype=bool)
    if mask.shape != (cols_left,):
        raise ContractError(f"有效列掩码长度应为 {cols_left}，收到 {mask.shape}")
    if not mask.any():
        raise ContractError("至少保留一个有效列")
    return mask


def shift_left(block: np.ndarray, zero_left: int, fld: Field,
               active_columns: np.ndarray | Sequence[bool] | None = None) -> np.ndarray:
    """左载荷先扣零点再归约到模域，无效列置域零。"""
    block = np.asarray(block, dtype=np.int64)
    mask = _active_mask(active_columns, block.shape[1])
    shifted = fld.reduce(block - int(zero_left))
    shifted[:, ~mask] = 0
    return shifted


def shift_right(right: np.ndarray, zero_right: int, fld: Field,
                active_columns: np.ndarray | Sequence[bool] | None = None) -> np.ndarray:
    """右载荷（权重）先扣零点再归约到模域，按有效列掩码停用对应行。"""
    right = np.asarray(right, dtype=np.int64)
    mask = _active_mask(active_columns, right.shape[0])
    shifted = fld.reduce(right - int(zero_right))
    shifted[~mask, :] = 0
    return shifted


@dataclass(frozen=True)
class CodedBlock:
    """调度端发给单个工作端的一个行块编码载荷。"""

    item_id: str
    weight_id: str
    worker: str
    part_index: int
    point: int
    row_offset: int
    residues: np.ndarray  # block_rows x cols_left，已是域元素


class Scheduler:
    """按公开合同流式产出各工作端的编码行块。"""

    def __init__(self, contract: Contract):
        self.contract = contract
        self.fld = contract.field

    def padded_row_count(self, item_id: str) -> int:
        item = self.contract.item(item_id)
        r = self.contract.row_parts
        return int(np.ceil(item.rows / r)) * r

    def iter_coded_blocks(
        self,
        item_id: str,
        left_parts: Iterable[np.ndarray],
        active_columns: np.ndarray | Sequence[bool] | None = None,
    ) -> Iterator[CodedBlock]:
        """逐块产出 (part, worker) 编码载荷，不物化整个编码矩阵。

        ``left_parts`` 依次给出 r 个等高行块（最后一块可含补齐域零行）。
        """
        contract = self.contract
        item = contract.item(item_id)
        r = contract.row_parts
        for j, part in enumerate(left_parts):
            if j >= r:
                raise ContractError(f"批项 {item_id} 行块数超过 row_parts={r}")
            part = np.asarray(part, dtype=np.int64)
            if part.ndim != 2 or part.shape[1] != item.cols_left:
                raise ContractError(
                    f"批项 {item_id} 第 {j} 块宽度应为 {item.cols_left}，"
                    f"收到 {part.shape}"
                )
            shifted = shift_left(part, item.zero_left, self.fld, active_columns)
            for worker, alpha in contract.points.items():
                scale = pow(int(alpha), j, self.fld.p)
                yield CodedBlock(
                    item_id=item.item_id,
                    weight_id=item.weight_id,
                    worker=worker,
                    part_index=j,
                    point=int(alpha),
                    row_offset=j * shifted.shape[0],
                    residues=(shifted * scale) % self.fld.p,
                )

    def split_rows(self, left: np.ndarray) -> list[np.ndarray]:
        """小样本工具：按合同切行，不整除时补域零行（补齐行不交付）。"""
        contract = self.contract
        r = contract.row_parts
        left = np.asarray(left, dtype=np.int64)
        block_rows = int(np.ceil(left.shape[0] / r))
        padded = np.zeros((block_rows * r, left.shape[1]), dtype=np.int64)
        padded[: left.shape[0]] = left
        return [padded[j * block_rows:(j + 1) * block_rows] for j in range(r)]


class Worker:
    """单个工作端：累加编码行块并计算指定权重上的模域矩阵乘。"""

    def __init__(self, name: str):
        self.name = name
        self._item: ItemContract | None = None
        self._contract: Contract | None = None
        self._bp: np.ndarray | None = None
        self._y: np.ndarray | None = None
        self._total_rows = 0
        self._seen_parts: set[int] = set()

    def start(self, contract: Contract, item_id: str, right: np.ndarray,
              active_columns: np.ndarray | Sequence[bool] | None = None) -> None:
        """登记批项与权重，初始化输出累加器。"""
        item = contract.item(item_id)
        right = np.asarray(right, dtype=np.int64)
        if right.shape != (item.cols_left, item.cols_right):
            raise ContractError(
                f"批项 {item_id} 权重形状应为 "
                f"{(item.cols_left, item.cols_right)}，收到 {right.shape}"
            )
        if self.name not in contract.points:
            raise ContractError(f"工作端 {self.name} 不在合同点表中")
        self._contract = contract
        self._item = item
        self._bp = shift_right(right, item.zero_right, contract.field, active_columns)
        r = contract.row_parts
        block_rows = int(np.ceil(item.rows / r))
        self._total_rows = block_rows * r
        self._y = np.zeros((self._total_rows, item.cols_right), dtype=np.int64)
        self._seen_parts.clear()

    def add_block(self, block: CodedBlock) -> None:
        """接收一个编码行块并累加其矩阵乘贡献。"""
        if self._item is None or self._contract is None or self._bp is None:
            raise RuntimeError("工作端尚未 start")
        item = self._item
        contract = self._contract
        if block.item_id != item.item_id:
            raise ContractError(
                f"工作端 {self.name} 收到批身份 {block.item_id}，"
                f"期望 {item.item_id}"
            )
        if block.weight_id != item.weight_id:
            raise ContractError(
                f"工作端 {self.name} 收到权重引用 {block.weight_id}，"
                f"期望 {item.weight_id}"
            )
        if block.worker != self.name:
            raise ContractError(
                f"载荷发给 {block.worker}，与工作端 {self.name} 不符"
            )
        if block.point != contract.point_of(self.name):
            raise ContractError("载荷域点与合同点表不符")
        if block.part_index in self._seen_parts:
            raise ContractError(
                f"工作端 {self.name} 重复承担行块 {block.part_index}"
            )
        end = block.row_offset + block.residues.shape[0]
        if end > self._total_rows or block.residues.shape[1] != item.cols_left:
            raise ContractError(
                f"工作端 {self.name} 收到边界形状有误的行块 "
                f"{block.part_index}（偏移 {block.row_offset}，"
                f"形状 {block.residues.shape}）"
            )
        contribution = contract.field.mat_mul(block.residues, self._bp)
        self._y[block.row_offset:end] = (
            self._y[block.row_offset:end] + contribution
        ) % contract.field.p
        self._seen_parts.add(block.part_index)

    def finish(self) -> Piece:
        """交齐全部行块后产出结果分片（含补齐行，由聚合端丢弃）。"""
        if self._item is None or self._contract is None:
            raise RuntimeError("工作端尚未 start")
        r = self._contract.row_parts
        if len(self._seen_parts) != r:
            missing = sorted(set(range(r)) - self._seen_parts)
            raise RuntimeError(
                f"工作端 {self.name} 未交齐行块，缺失 {missing}"
            )
        return self._piece(0, self._total_rows)

    def iter_chunks(self, chunk_rows: int) -> Iterator[Piece]:
        """把完整分片按行跨度切成可逐块上报的 Piece。"""
        if self._y is None or self._item is None:
            raise RuntimeError("工作端尚未 start")
        for offset in range(0, self._total_rows, chunk_rows):
            yield self._piece(offset, min(offset + chunk_rows, self._total_rows))

    def _piece(self, row_offset: int, row_end: int) -> Piece:
        assert self._item is not None and self._contract is not None
        assert self._y is not None
        residues = self._y[row_offset:row_end].copy()
        return Piece(
            item_id=self._item.item_id,
            weight_id=self._item.weight_id,
            worker=self.name,
            point=self._contract.point_of(self.name),
            row_offset=row_offset,
            rows=row_end - row_offset,
            residues=residues,
            identity=piece_identity(
                self._item.item_id, self._item.weight_id, self.name,
                self._contract.point_of(self.name), row_offset, residues,
            ),
        )
