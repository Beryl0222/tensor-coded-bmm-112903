"""合成交换包驱动：解析 ``exchange.json`` 风格的离线回收序列。

交换包不依赖真实设备或模型权重：调度端按公开合同编码，工作端本地计算，
再按 ``responses`` 注入 missing / error / wrong-weights 事件。事件语义：

* ``missing``：已声明永久不可用，计入删除名额；
* ``error``：在编码结果的指定行列上多加给定域元素，其余元素照合同；
* ``wrong-weights``：引用了其他权重，按删除处理并单独留证。

批项之间完全隔离，一个批项闭合失败不抛出到另一个批项的处理流程中。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

import numpy as np

from coded_bmm.aggregator import (
    Aggregator,
    DecodeConflict,
    ToleranceNotMet,
)
from coded_bmm.coding import Scheduler, Worker
from coded_bmm.contract import Contract, ItemContract, range_bound
from coded_bmm.piece import Piece
from coded_bmm.workspace import Workspace


@dataclass
class BundleOutcome:
    """单个批项的处理结果。"""

    item_id: str
    approved: bool
    receipts: tuple
    conflict: DecodeConflict | None
    tolerance_error: ToleranceNotMet | None
    deployed: np.ndarray | None
    signed: np.ndarray | None


def load_contract(bundle: Mapping[str, Any]) -> Contract:
    """从交换包字典构造并校验公开合同。"""
    signed_cap = int(bundle["limits"]["signed_cap"])
    specs: list[ItemContract] = []
    for raw in bundle["items"]:
        left = np.asarray(raw["left"], dtype=np.int64)
        right = np.asarray(raw["right"], dtype=np.int64)
        active = left.shape[1]
        bound = range_bound(
            int(np.max(np.abs(left))),
            int(np.max(np.abs(right))),
            int(raw["zeros"][0]),
            int(raw["zeros"][1]),
            active,
        )
        specs.append(ItemContract(
            item_id=str(raw["id"]),
            weight_id=str(raw["weight_id"]),
            rows=int(left.shape[0]),
            cols_left=int(left.shape[1]),
            cols_right=int(right.shape[1]),
            zero_left=int(raw["zeros"][0]),
            zero_right=int(raw["zeros"][1]),
            scale_left=float(raw["scale"][0]),
            scale_right=float(raw["scale"][1]),
            clip_min=int(raw["clip"][0]),
            clip_max=int(raw["clip"][1]),
            active_cols=active,
            bound=bound,
            signed_cap=signed_cap,
        ))
    return Contract.build(
        modulus=int(bundle["field"]),
        points={str(k): int(v) for k, v in bundle["points"].items()},
        row_parts=int(bundle["row_parts"]),
        max_erasures=int(bundle["max_erasures"]),
        max_errors=int(bundle["max_errors"]),
        item_specs=specs,
        signed_cap=signed_cap,
    )


def _produce_pieces(bundle: Mapping[str, Any], contract: Contract,
                    item_raw: Mapping[str, Any], worker: str) -> list[Piece]:
    """调度+工作端本地复算，产出该工作端对该批项的逐行块分片。"""
    scheduler = Scheduler(contract)
    left = np.asarray(item_raw["left"], dtype=np.int64)
    parts = scheduler.split_rows(left)
    block_rows = parts[0].shape[0]
    worker_node = Worker(worker)
    worker_node.start(
        contract, str(item_raw["id"]),
        np.asarray(item_raw["right"], dtype=np.int64),
    )
    for block in scheduler.iter_coded_blocks(str(item_raw["id"]), parts):
        if block.worker == worker:
            worker_node.add_block(block)
    return list(worker_node.iter_chunks(block_rows))


def run_bundle(bundle: Mapping[str, Any], workspace: Workspace) -> dict[str, BundleOutcome]:
    """执行完整交换包，返回每个批项独立的处理结果。"""
    contract = load_contract(bundle)
    aggregator = Aggregator(contract, workspace)
    outcomes: dict[str, BundleOutcome] = {}

    for item_raw in bundle["items"]:
        item_id = str(item_raw["id"])
        events = {str(row[0]): row for row in bundle["responses"][item_id]}
        for worker in contract.points:
            event = events.get(worker)
            if event is None:
                continue
            status = event[1]
            if status == "missing":
                aggregator.mark_missing(item_id, worker)
                continue
            pieces = _produce_pieces(bundle, contract, item_raw, worker)
            for piece in pieces:
                if status == "error":
                    _, _, err_row, err_col, delta = event
                    piece = piece.inject_field_error(
                        contract.field, int(err_row), int(err_col), int(delta),
                    )
                elif status == "wrong-weights":
                    # 引用了其他权重：替换权重身份并重新登记摘要，
                    # 聚合端识别为权重不符，按已声明删除处理
                    object.__setattr__(piece, "weight_id", str(event[2]))
                    object.__setattr__(
                        piece, "identity", piece.recompute_identity(),
                    )
                elif status != "ok":
                    raise ValueError(f"未知回收事件：{status}")
                aggregator.ingest(piece)

        conflict: DecodeConflict | None = None
        tol_error: ToleranceNotMet | None = None
        deployed = None
        signed = None
        try:
            signed = aggregator.recover_signed(item_id)
            from coded_bmm.deployment import DeploymentView
            deployed = DeploymentView(aggregator).deploy_item(item_id)
            approved = True
        except DecodeConflict as exc:
            conflict = exc
            approved = False
        except ToleranceNotMet as exc:
            tol_error = exc
            approved = False
        outcomes[item_id] = BundleOutcome(
            item_id=item_id,
            approved=approved,
            receipts=tuple(aggregator.receipts(item_id)),
            conflict=conflict,
            tolerance_error=tol_error,
            deployed=deployed,
            signed=signed,
        )
    return outcomes
