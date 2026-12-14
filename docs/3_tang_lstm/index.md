# 03 · 用双层 LSTM 续写唐诗

给模型一个首句，它预测下一个字符，再把自己写出的字送回模型。训练时先把一首诗错开一位，变成一串「读到这里，下一字是什么」的小题。

| 先读哪一页 | 主要问题 | 对应代码 |
| --- | --- | --- |
| [字符序列与 LSTM](model.md) | 输入和答案怎样错位，状态如何跨时间步传递 | `data.py`、`model.py`、`train.py` |
| [填充对照与生成样例](evaluation.md) | 为什么左填充的困惑度更低，右填充的五首续写却都能自行收尾 | `generate.py` 与两组实验记录 |

## 实验设置

课程数据原有 57,580 条序列，以字符和标点为单位，每条预存 125 个位置。按完整序列去重并保留原顺序后有 56,431 条，切为前 50,787 条训练、后 5,644 条逐轮评估。代码和 CSV 使用 `test` 命名，笔记称这 5,644 首诗为验证集，因为它们也用于挑选权重。

两组使用同一套双层 LSTM，字向量宽度 256、隐藏状态宽度 384、Dropout 0.1，合计 6,521,701 个参数。用 Adam 训练 25 轮，批大小 64，按验证交叉熵保存最低的一轮。两组分别把填充符留在正文左侧或移到右侧。

## 运行 Demo

从仓库根目录运行。已有 `deeplearn` 环境时可直接运行 Python 命令。根据本地目录修改 `course_dir`。

```bash
python -m pip install -r code/3_tang_lstm/requirements.txt
course_dir=../../class/deeplearning
mkdir -p code/3_tang_lstm/data
cp "$course_dir/task3/tang.npz" code/3_tang_lstm/data/
python code/3_tang_lstm/train.py --padding right
python code/3_tang_lstm/generate.py --padding right --start '春江花月夜，'
```

`--padding left` 选择左填充。省略 `--start` 会运行验证集评估，并续写五个固定首句。生成默认用贪心解码，添加 `--top-k 5` 可以尝试在五个高分候选中采样。

如要复核保存的实验，把课程目录 `task3/commit/result1/poetry.pth` 放到 `code/3_tang_lstm/results/left/`，把 `task3/commit/result/poetry.pth` 放到 `code/3_tang_lstm/results/right/`。参见[完整源代码](https://github.com/Accelerator-xm/DP_notebook/tree/main/code/3_tang_lstm)。
