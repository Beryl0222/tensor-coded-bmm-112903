"""回收分片与可复算的结果身份。

分片身份对（批项、权重、工作端、域点、行跨度、域元素矩阵）做规范哈希；
聚合端可以重新按合同计算同一身份来比对，传输途中被篡改的分片会在身份
核验阶段暴露。身份只覆盖域元素与定位信息，不依赖任何外部密钥。
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from coded_bmm.field import Field


def piece_identity(item_id: str, weight_id: str, worker: str, point: int,
                   row_offset: int, residues: np.ndarray) -> str:
    """计算分片的规范身份摘要。"""
    payload = json.dumps(
        {
            "item_id": item_id,
            "weight_id": weight_id,
            "worker": worker,
            "point": int(point),
            "row_offset": int(row_offset),
            "residues": np.asarray(residues, dtype=np.int64).tolist(),
        },
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class Piece:
    """工作端对一个行跨度上报的编码结果。"""

    item_id: str
    weight_id: str
    worker: str
    point: int
    row_offset: int
    rows: int
    residues: np.ndarray
    identity: str

    def recompute_identity(self) -> str:
        return piece_identity(
            self.item_id, self.weight_id, self.worker,
            self.point, self.row_offset, self.residues,
        )

    def with_residues(self, residues: np.ndarray) -> "Piece":
        """替换域元素并重新登记身份（用于模拟错误注入/重算更正）。"""
        residues = np.asarray(residues, dtype=np.int64)
        return Piece(
            item_id=self.item_id,
            weight_id=self.weight_id,
            worker=self.worker,
            point=self.point,
            row_offset=self.row_offset,
            rows=residues.shape[0],
            residues=residues,
            identity=piece_identity(
                self.item_id, self.weight_id, self.worker,
                self.point, self.row_offset, residues,
            ),
        )

    def inject_field_error(self, fld: Field, row: int, col: int,
                           delta: int) -> "Piece":
        """交换包 error 事件：在指定行列上多加一个域元素。"""
        if not (0 <= row < self.rows):
            raise IndexError(f"错误事件行 {row} 越界（分片 {self.rows} 行）")
        n_cols = self.residues.shape[1]
        if not (0 <= col < n_cols):
            raise IndexError(f"错误事件列 {col} 越界（分片 {n_cols} 列）")
        residues = self.residues.copy()
        residues[row, col] = (residues[row, col] + int(delta)) % fld.p
        return self.with_residues(residues)
