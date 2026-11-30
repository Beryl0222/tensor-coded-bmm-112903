"""部署端：用登记的激活缩放消费已批准区域，并展示回退来源。

整数累加 s 对应两边 scale 的乘积：``z = round(s * scale_left * scale_right)``，
再裁剪到登记的 clip 区间。每个区域的凭证同时说明它是纯删除插值恢复还是
经过错误纠正、使用了哪些工作端的证据，部署端因此能看到自己实际回退到了
哪个有效计算。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np

from coded_bmm.aggregator import Aggregator, RegionReceipt, signed_residues
from coded_bmm.contract import ItemContract


@dataclass(frozen=True)
class DeployedRows:
    """一个已批准区域的部署结果。"""

    item_id: str
    row_offset: int
    rows: int
    values: np.ndarray
    clipped: np.ndarray
    receipt: RegionReceipt

    @property
    def fallback(self) -> str:
        """人类可读的有效计算来源说明。"""
        if self.receipt.guarantee != "formal-tolerance":
            return (
                "降级读取：仅用 "
                f"{', '.join(self.receipt.good_workers)} 的零错误插值，"
                "未兑现登记容错名额"
            )
        if self.receipt.mode == "erasure-interpolation" \
                and not self.receipt.erasures:
            return "全量工作端证据，直接拉格朗日还原"
        if self.receipt.mode == "erasure-interpolation":
            return (
                "删除容忍还原：搁置 "
                f"{', '.join(self.receipt.erasures) or '无'}，"
                f"由 {', '.join(self.receipt.good_workers)} 插值"
            )
        return (
            "错误纠正还原：纠正工作端 "
            f"{', '.join(sorted(self.receipt.corrected_workers)) or '无'}，"
            f"删除 {', '.join(self.receipt.erasures) or '无'}"
        )


class DeploymentView:
    """按批项合同把批准区域转成部署侧激活值。"""

    def __init__(self, aggregator: Aggregator):
        self.aggregator = aggregator

    def deploy_region(self, item_id: str, row_offset: int, *,
                      allow_degraded: bool = False) -> DeployedRows:
        contract = self.aggregator.contract
        item = contract.item(item_id)
        decoded = self.aggregator.read_region(
            item_id, row_offset, allow_degraded=allow_degraded,
        )
        receipt = self.aggregator._chunks[item_id][row_offset].receipt
        assert receipt is not None
        # 跨度 k 的第 j 个系数对应输出第 j 个物理行块的第 k 个相对行；
        # 本区域取每个块在该相对位置上的那一行
        signed = np.concatenate([
            signed_residues(decoded.coeffs[j], item.bound, contract.field.p)
            for j in range(contract.row_parts)
        ], axis=0)
        values, clipped = deploy_rows(signed, item)
        return DeployedRows(
            item_id=item_id,
            row_offset=row_offset,
            rows=decoded.coeffs.shape[1] * contract.row_parts,
            values=values,
            clipped=clipped,
            receipt=receipt,
        )

    def deploy_item(self, item_id: str, *,
                    allow_degraded: bool = False) -> np.ndarray:
        """流式部署整个批项，返回裁剪后的激活矩阵，补齐行已丢弃。"""
        contract = self.aggregator.contract
        item = contract.item(item_id)
        r = contract.row_parts
        decoded_chunks = list(self.aggregator.stream_item(
            item_id, allow_degraded=allow_degraded,
        ))
        chunk_rows = decoded_chunks[0].coeffs.shape[1]
        total = r * chunk_rows
        assembled = np.empty((total, item.cols_right), dtype=np.int64)
        for k, decoded in enumerate(decoded_chunks):
            for rel in range(chunk_rows):
                signed = signed_residues(
                    decoded.coeffs[k, rel:rel + 1], item.bound,
                    contract.field.p,
                )
                _values, clipped = deploy_rows(signed, item)
                assembled[k * chunk_rows + rel] = clipped[0]
        return assembled[: item.rows]


def deploy_rows(signed: np.ndarray, item: ItemContract) -> tuple[np.ndarray, np.ndarray]:
    """按登记缩放四舍五入，并裁剪到 clip 区间。"""
    signed = np.asarray(signed, dtype=np.int64)
    scaled = signed.astype(np.float64) * item.scale_left * item.scale_right
    values = np.rint(scaled).astype(np.int64)
    clipped = np.clip(values, item.clip_min, item.clip_max).astype(np.int64)
    return values, clipped
