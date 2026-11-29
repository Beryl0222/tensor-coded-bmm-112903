# 容错批投影交换包

交换包描述可分发到工作端的定点样本及带缺失和错误的合成回收序列。

`inputs/exchange.json` 是可离线使用的合成交换包，字段及单位见 [交换格式](交换格式.md)。解析交换包不需要设备、模型权重或额外数据。依赖使用 Python 3.11 与 NumPy 2.2.6。

```sh
python3 -m pip install -r requirements.txt
python3 -m unittest discover -s tests -v
```

已准备的测试检查交换包内容及 NumPy 对这些输入的解读。
