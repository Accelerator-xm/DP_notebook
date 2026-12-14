# BLEU 与翻译样例

## 两组配置怎样选模

| 配置 | 头数 / 单头维度 | Dropout | 选中的轮次 | 验证交叉熵 | 测试 BLEU-4 |
| --- | --- | ---: | ---: | ---: | ---: |
| 第一组 | 8 / 32 | 0.1 | 11 | 2.7911 | 19.75 |
| 第二组 | 4 / 64 | 0.2 | 18 | 2.7259 | 20.65 |

[![两组配置的训练与验证损失，标记第一组第 11 轮、第二组第 18 轮的最低验证损失。](assets/loss_comparison.png)](assets/loss_comparison.png)

损失在每个批次内跳过 PAD，再对批次取平均。两组都训练 20 轮，图上的点是各组保存权重的位置。
{: .figure-caption }

第一组训练损失降得更快，但第 11 轮后验证损失总体回升。第二组的验证损失到第 18 轮才达到最低，测试 BLEU 多 **0.90** 分。这里同时改了头数和 Dropout，分数差对应两项设置合在一起的变化。

## 译文更短，BLEU 为什么还能上升 { #bleu }

BLEU 统计译文和参考译文中连续 n 个词的匹配情况。BLEU-4 将 1 至 4 元组的修正精度取几何平均，再乘上长度惩罚 BP。译文总体过短时，BP 会小于 1。这次以 0–100 分报告，采用 SacreBLEU 2.6.0，保留大小写和课程原有分词（`tokenize='none'`），每句一条参考译文。

| 指标 | 第一组 | 第二组 |
| --- | ---: | ---: |
| 1 元组匹配精度 | 53.93% | 55.28% |
| 2 元组匹配精度 | 25.86% | 27.63% |
| 3 元组匹配精度 | 14.69% | 16.11% |
| 4 元组匹配精度 | 8.81% | 9.84% |
| 长度惩罚 BP | 0.9582 | 0.9309 |

第二组译文总体更短，受到的长度惩罚更大。四阶匹配精度都提高了，合起来抵消了长度带来的扣分。两组沿用同一批课程句对。按读取后的中文源句字面比对，测试集有 1 条源句也出现在训练集中，其搭配的英文句子不同。

## 回到句子检查错误

源句为「第二 , 综合治理 .」，课程参考译文为 `second , comprehensive management .`。第一组生成 `second , comprehensively tackle the existing problems .`，补入了原文里未交代的 `existing problems`。第二组生成 `second , comprehensively comprehensively managing the economy .`，出现重复并增加了 `economy`。在另一个金融术语样例中，第二组还把「库」译成了 `reservoir area`。这些细节需要对照原文和译文逐句看。

| 保存的记录 | 第一组 | 第二组 |
| --- | --- | --- |
| 配置与测试指标 | [配置](records/baseline_config.json) · [指标与 BLEU 签名](records/baseline_metrics.json) | [配置](records/regularized_config.json) · [指标与 BLEU 签名](records/regularized_metrics.json) |
| 逐轮记录 | [CSV](records/baseline_history.csv) | [CSV](records/regularized_history.csv) |
| 两条测试样例 | [原文、参考和译文](records/baseline_examples.json) | [原文、参考和译文](records/regularized_examples.json) |

[数据规模与词表记录](records/data_stats.json)
