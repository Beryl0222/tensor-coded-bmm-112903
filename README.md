# 容错批投影交换包与分片整数 BMM 算子库

交换包描述可分发到工作端的定点样本及带缺失和错误的合成回收序列。
`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见
[交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。
依赖使用 Python 3.11 与 NumPy 2.2.6，全部计算在 CPU 上完成。

## 算子库 `coded_bmm`

| 模块 | 职责 |
| --- | --- |
| `field.py` | 素数模域、Montgomery 批量求逆、模域线性求解、分块矩阵乘、多项式运算 |
| `workspace.py` | 额外活跃数值/索引单元记账，超预算立即拒绝，强制流式实现 |
| `contract.py` | 公开合同、有效列、零点与范围界；带符号容量不足时合同直接拒绝 |
| `coding.py` | 调度端行块多项式编码、工作端模域整数 BMM（不持有原始全量批） |
| `piece.py` | 回收分片与可复算的 SHA-256 结果身份 |
| `decoder.py` | 向量化删除插值 + 逐元素 Berlekamp-Welch 错误纠正 |
| `aggregator.py` | 逐块接收、早期可恢复程度、正式容错兑现、带符号还原 |
| `deployment.py` | 按登记激活/缩放消费已批准区域，并展示回退到哪个有效计算 |
| `exchange.py` | 驱动 `exchange.json` 的 missing / error / wrong-weights 事件 |

### 关键保证

- **可解条件**：工作端数满足 `n >= row_parts + 2*max_errors + max_erasures`，
  合同构造时强制；不满足时拒绝登记而不是静默降级。
- **带符号还原**：合同先证明 `2*bound+1 <= p` 且 `bound <= signed_cap`，
  代表元按唯一区间映射回负数；任何结果超出登记界都抛 `SignedOverflow`，
  绝不把模域绕回值解释成负数。
- **容错兑现**：早期 `region_status` 只报告可恢复程度；`read_region`
  默认要求兑现全部登记名额，证据不足抛 `ToleranceNotMet`。超名额矛盾抛
  `DecodeConflict` 并带涉及的工作端与行块偏移。
- **批项隔离**：一个批项无法批准不影响其他已闭合批项继续可用。
- **内存受限**：聚合端按行跨度接收，`read_region(decode_rows_limit=...)`
  把大块再切行段解码，`Workspace` 峰值只与段大小相关，不随总行数膨胀。
- **第二批重兑**：更换权重或加入新工作端时构造新合同，重新走同一套
  编码、接收与容错流程，恢复保证不变。

## 运行

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

测试覆盖模域与合同校验、干净/删除/错误/错权重恢复、矛盾与边界上报、
带符号绕回拒绝、80 万行级流式处理（不物化原输入和编码矩阵）、以及第二批
换权重并加入新工作端后的重新兑现。
