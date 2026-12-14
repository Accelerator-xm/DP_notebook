# 字符序列与 LSTM

## 把一首诗错开一位

数据表里有 8,293 个字符和特殊标记。`<START>` 开始一首诗，`<EOP>` 结束一首诗，`</s>` 在本实验中用作 PAD。假设要训练的极短序列是 `<START> 春 风 <EOP> PAD`，即可在一个前向中完成下列预测。

| 输入位置 | `<START>` | 春 | 风 | `<EOP>` |
| --- | --- | --- | --- | --- |
| 目标位置 | 春 | 风 | `<EOP>` | PAD |
| 计入损失 | ✓ | ✓ | ✓ |  |

```python
output, _ = model(batch[:, :-1])
target = batch[:, 1:].reshape(-1)
loss = loss_func(output, target)  # CrossEntropyLoss(ignore_index=pad_id)
```

训练始终把真实字符作为下一步的输入，这种做法叫 teacher forcing。像[图像分类的交叉熵](../1_mnist_cnn/training.md#loss)一样，每个预测位置都要在一组 logits 里找到正确答案。本章的类别是词表里的字符，统计时跳过 PAD 目标。

## 隐藏状态如何接续

输入编号 `B × T` 先查字向量表，变成 `B × T × 256`。两层 LSTM 在时间步之间携带隐藏状态 `h` 和细胞状态 `c`。遗忘门控制旧记忆保留多少，输入门控制当前信息写入多少，输出门控制从新记忆读出多少。每个时间步的 384 维输出经 `Linear → ReLU → Dropout → Linear` 投影到 8,293 个字符分数，最后展成 `(B × T) × 8,293` 以计算损失。

续写时从零状态出发，先逐字读入给定的首句。首句喂完后，每一步保留上一步的 `(h, c)`，只送入一个字符。贪心模式总选择得分最高的字，Top-k 模式则在得分最高的 k 个字中按归一化概率抽样。遇到 `<EOP>` 时停止。

## 填充位置为什么影响续写 { #padding }

| 方式 | 同一首短诗的序列 | 模型读到首字前经历的步骤 |
| --- | --- | --- |
| 左填充 | `PAD PAD <START> 春 风 <EOP>` | 先处理两个 PAD |
| 右填充 | `<START> 春 风 <EOP> PAD PAD` | 从零状态开始读 `<START>` |

`padding_idx` 让 PAD 的嵌入为零，`ignore_index` 跳过目标为 PAD 的损失。左侧的零向量依然会经过 LSTM 的门控和偏置，读到 `<START>` 时的状态可能已经改变；如果它前面有 PAD，`<START>` 本身也会成为一个训练目标。右填充与续写时从零状态直接读 `<START>` 的路径一致。

这里的处理和实验四的[注意力掩码](../4_transformer_translation/model.md#mask)相互对应。LSTM 按顺序更新状态，Transformer 则通过掩码控制每个位置能读哪些 token。
