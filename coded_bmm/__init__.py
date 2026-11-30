"""CPU 可复用的分片整数 BMM、纠删传输与恢复算子。

模块划分：

* :mod:`coded_bmm.field`      素数模域、批量求逆、模域线性求解、多项式运算
* :mod:`coded_bmm.workspace`  额外活跃数值/索引单元记账
* :mod:`coded_bmm.contract`   公开合同、有效列、范围界与带符号容量校验
* :mod:`coded_bmm.coding`     零点平移、行块多项式编码、工作端模域矩阵乘
* :mod:`coded_bmm.piece`      回收分片与可复算结果身份
* :mod:`coded_bmm.decoder`    Berlekamp-Welch 删除+错误解码
* :mod:`coded_bmm.aggregator` 逐块接收、早期可恢复程度、正式兑现容错
* :mod:`coded_bmm.deployment` 按登记激活/缩放消费已批准区域与回退来源
* :mod:`coded_bmm.exchange`   合成交换包驱动
"""

from coded_bmm.aggregator import Aggregator, RegionReceipt, ToleranceNotMet
from coded_bmm.contract import Contract, ItemContract, ContractError, range_bound
from coded_bmm.coding import Scheduler, Worker, shift_left, shift_right
from coded_bmm.decoder import DecodeConflict, decode_rows
from coded_bmm.deployment import DeploymentView, deploy_rows
from coded_bmm.field import Field, InconsistentSystem
from coded_bmm.piece import Piece, piece_identity
from coded_bmm.workspace import Workspace, WorkspaceLimit

__all__ = [
    "Aggregator",
    "RegionReceipt",
    "ToleranceNotMet",
    "Contract",
    "ItemContract",
    "ContractError",
    "range_bound",
    "Scheduler",
    "Worker",
    "shift_left",
    "shift_right",
    "DecodeConflict",
    "decode_rows",
    "DeploymentView",
    "deploy_rows",
    "Field",
    "InconsistentSystem",
    "Piece",
    "piece_identity",
    "Workspace",
    "WorkspaceLimit",
]
