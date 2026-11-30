"""工作区记账。

交换格式规定“工作区按额外活跃数值与索引单元计”。这里把算子运行期间
额外申请的、与最终交付结果无关的活跃数组逐单元记账，数值数组按元素数、
索引数组按索引条目数计入同一预算。调用方通过 :meth:`Workspace.charge`
申请单元，超预算立即抛出 :class:`WorkspaceLimit`，从而强制实现保持流式。
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import numpy as np


class WorkspaceLimit(RuntimeError):
    """额外工作区超出登记预算。"""


class Workspace:
    """记录当前同时活跃的额外单元数与历史峰值。"""

    def __init__(self, budget: int | None):
        if budget is not None and budget < 0:
            raise ValueError("工作区预算不能为负")
        self.budget = None if budget is None else int(budget)
        self.active = 0
        self.peak = 0

    def charge(self, cells: int) -> int:
        """登记 ``cells`` 个新活跃单元，返回登记后的总量。"""
        cells = int(cells)
        if cells < 0:
            raise ValueError("回退单元数不能为负")
        if self.budget is not None and self.active + cells > self.budget:
            raise WorkspaceLimit(
                f"额外工作区 {self.active + cells} 单元超过预算 {self.budget}"
            )
        self.active += cells
        self.peak = max(self.peak, self.active)
        return self.active

    def release(self, cells: int) -> None:
        """释放先前登记的单元。"""
        cells = int(cells)
        if cells > self.active:
            raise RuntimeError("释放量超过已登记工作区")
        self.active -= cells

    @contextmanager
    def scoped(self, cells: int) -> Iterator[int]:
        """上下文形式：进入时登记，退出时释放。"""
        self.charge(cells)
        try:
            yield self.active
        finally:
            self.release(cells)

    def array_cells(self, array: np.ndarray) -> int:
        """一个数组占用的单元数（索引/数值同口径，按条目计）。"""
        return int(np.asarray(array).size)
