"""公开合同：批项形状、零点、有效列、模域与带符号容量。

调度端按公开合同对同一批矩阵的行块编码；工作端只需要合同中与自己相关的
部分。合同在构造时完成全部静态校验，包括恢复带符号整数所必需的范围界证明：
真实累加绝对值的上界 ``B`` 必须满足 ``2B + 1 <= p`` 且 ``B <= signed_cap``，
否则模域回绕值无法与合法带符号结果区分，合同直接拒绝。
"""

from __future__ import annotations

from dataclasses import dataclass, field as dc_field
from typing import Mapping, Sequence

import numpy as np

from coded_bmm.field import Field


class ContractError(ValueError):
    """合同形状、名额、零点或范围界不合法。"""


def range_bound(left_max_abs: int, right_max_abs: int,
                zero_left: int, zero_right: int, active_cols: int) -> int:
    """真实带符号整数累加绝对值的最坏上界。

    平移后每个因子的绝对值上界为对应输入的最大绝对值加上零点绝对值；
    点积共有 ``active_cols`` 个有效列。
    """
    if active_cols <= 0:
        raise ContractError("有效列数必须为正")
    bound_l = int(left_max_abs) + abs(int(zero_left))
    bound_r = int(right_max_abs) + abs(int(zero_right))
    if bound_l < 0 or bound_r < 0:
        raise ContractError("输入范围上界不能为负")
    return active_cols * bound_l * bound_r


@dataclass(frozen=True)
class ItemContract:
    """单个批项的公开合同。"""

    item_id: str
    weight_id: str
    rows: int
    cols_left: int
    cols_right: int
    zero_left: int
    zero_right: int
    scale_left: float
    scale_right: float
    clip_min: int
    clip_max: int
    active_cols: int
    bound: int
    signed_cap: int

    @property
    def output_shape(self) -> tuple[int, int]:
        return (self.rows, self.cols_right)

    def check_weights(self, weight_id: str) -> None:
        if weight_id != self.weight_id:
            raise ContractError(
                f"批项 {self.item_id} 登记权重 {self.weight_id}，"
                f"收到引用 {weight_id}"
            )


@dataclass(frozen=True)
class Contract:
    """整批的公开合同。"""

    field: Field
    points: Mapping[str, int]
    row_parts: int
    max_erasures: int
    max_errors: int
    items: Mapping[str, ItemContract]
    signed_cap: int
    _point_index: Mapping[str, int] = dc_field(compare=False, repr=False)

    @staticmethod
    def build(
        modulus: int,
        points: Mapping[str, int],
        row_parts: int,
        max_erasures: int,
        max_errors: int,
        item_specs: Sequence[ItemContract | dict],
        signed_cap: int,
    ) -> "Contract":
        """校验并构造合同。

        ``item_specs`` 的元素可以是现成的 :class:`ItemContract`，也可以是
        含其全部构造字段的字典。
        """
        fld = Field(modulus)
        if not points:
            raise ContractError("至少需要一个工作端点")
        if row_parts <= 0:
            raise ContractError("row_parts 必须为正")
        if max_erasures < 0 or max_errors < 0:
            raise ContractError("容错名额不能为负")
        point_values = [int(v) for v in points.values()]
        if any(v <= 0 or v >= fld.p for v in point_values):
            raise ContractError("工作端点必须是非零域元素")
        if len(set(point_values)) != len(point_values):
            raise ContractError("工作端点必须互异")
        # 可解条件 n >= r + s + 2e（Berlekamp-Welch，含已知删除）
        needed = row_parts + 2 * max_errors + max_erasures
        if len(points) < needed:
            raise ContractError(
                f"工作端 {len(points)} 个不足以兑现 "
                f"row_parts={row_parts}、{max_erasures} 删除、{max_errors} 错误"
                f"（至少需要 {needed} 个）"
            )
        if signed_cap <= 0:
            raise ContractError("signed_cap 必须为正")
        if 2 * signed_cap + 1 > fld.p:
            raise ContractError(
                f"模域 p={fld.p} 无法区分 [-{signed_cap}, {signed_cap}] 内的"
                "带符号累加，需要 p >= 2*signed_cap+1"
            )

        built: dict[str, ItemContract] = {}
        index: dict[str, int] = {}
        for pos, (worker, value) in enumerate(points.items()):
            index[worker] = pos
        for spec in item_specs:
            item = _build_item(spec, fld, row_parts, signed_cap)
            if item.item_id in built:
                raise ContractError(f"批项 id 重复：{item.item_id}")
            built[item.item_id] = item
        return Contract(
            field=fld,
            points=dict(points),
            row_parts=row_parts,
            max_erasures=max_erasures,
            max_errors=max_errors,
            items=built,
            signed_cap=signed_cap,
            _point_index=index,
        )

    @property
    def worker_count(self) -> int:
        return len(self.points)

    def point_of(self, worker: str) -> int:
        if worker not in self.points:
            raise ContractError(f"未知工作端：{worker}")
        return self.points[worker]

    def worker_index(self, worker: str) -> int:
        return self._point_index[worker]

    def point_array(self, workers: Sequence[str]) -> np.ndarray:
        return np.array([self.point_of(w) for w in workers], dtype=np.int64)

    def item(self, item_id: str) -> ItemContract:
        try:
            return self.items[item_id]
        except KeyError:
            raise ContractError(f"未知批项：{item_id}") from None


def _build_item(spec: ItemContract | dict, fld: Field, row_parts: int,
                signed_cap: int) -> ItemContract:
    if isinstance(spec, ItemContract):
        item = spec
    else:
        try:
            item = ItemContract(**spec)
        except TypeError as exc:
            raise ContractError(f"批项规格字段不完整：{exc}") from None
    if item.rows <= 0 or item.cols_left <= 0 or item.cols_right <= 0:
        raise ContractError(f"批项 {item.item_id} 形状必须为正")
    if item.rows % row_parts != 0:
        raise ContractError(
            f"批项 {item.item_id} 行数 {item.rows} 不能被 row_parts "
            f"{row_parts} 整除；不整除时应由调度端补齐域零行"
        )
    if not (1 <= item.active_cols <= item.cols_left):
        raise ContractError(
            f"批项 {item.item_id} 有效列 {item.active_cols} 超出收缩维 "
            f"{item.cols_left}"
        )
    if item.clip_min > item.clip_max:
        raise ContractError(f"批项 {item.item_id} 裁剪区间倒置")
    if item.scale_left <= 0 or item.scale_right <= 0:
        raise ContractError(f"批项 {item.item_id} 缩放必须为正")
    if item.bound < 0:
        raise ContractError(f"批项 {item.item_id} 范围界不能为负")
    if item.bound > signed_cap:
        raise ContractError(
            f"批项 {item.item_id} 累加界 {item.bound} 超过 signed_cap "
            f"{signed_cap}，超表示范围的绕回值不得解释为带符号结果"
        )
    if 2 * item.bound + 1 > fld.p:
        raise ContractError(
            f"批项 {item.item_id} 模域 p={fld.p} 小于 2*bound+1="
            f"{2 * item.bound + 1}，无法无歧义还原带符号累加"
        )
    return item
