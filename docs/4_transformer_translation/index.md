# 04 · 用 Transformer 做中译英

给定分好词的中文句子，编码器先把整句变成上下文表示。解码器从起始标记出发，每次结合原文和已生成的英文前缀预测一个词，直到输出结束标记。

| 先读哪一页 | 主要问题 | 对应代码 |
| --- | --- | --- |
| [编解码器与掩码](model.md) | 目标位置能看哪里，交叉注意力从哪边取 Q、K、V | `data.py`、`model.py` |
| [BLEU 与翻译样例](evaluation.md) | 训练损失更低的一组为何 BLEU 更低，译文具体错在哪里 | `train.py`、`translate.py` |

## 实验设置

| 项目 | 设置 |
| --- | --- |
| 数据 | 课程 NiuTrans 平行语料，100,000 对训练、400 对验证、1,000 对测试 |
| 词表 | 按课程格式用空格切分。从训练集建中英文词表，分别有 53,713、35,029 项 |
| 模型 | 编码器和解码器各 3 层，隐藏宽度 256，FFN 宽度 512，共 35,776,469 个参数 |
| 训练 | 20 轮，批大小 64，Adam，学习率 0.0003。每组按最低验证损失选模 |
| 测试 | 贪心解码生成 1,000 条译文，用 SacreBLEU 计算语料级 BLEU-4 |

两次实验用同一套数据和模型宽度。第一组采用 8 个注意力头和 0.1 的 Dropout，得到 **19.75 BLEU**；第二组用 4 头和 0.2 的 Dropout，得到 **20.65 BLEU**。

## 运行 Demo

从仓库根目录运行，将课程压缩包中的四个文件解压到对应子目录。已有 `deeplearn` 环境时可直接使用，根据本地目录修改 `course_dir`。

```bash
python -m pip install -r code/4_transformer_translation/requirements.txt
course_dir=../../class/deeplearning
mkdir -p code/4_transformer_translation/data
tar -xzf "$course_dir/task4/sample.tar.gz" \
  -C code/4_transformer_translation/data --strip-components=1 \
  sample-submission-version/TM-training-set/chinese.txt \
  sample-submission-version/TM-training-set/english.txt \
  sample-submission-version/Dev-set/Niu.dev.txt \
  sample-submission-version/Reference-for-evaluation/Niu.test.reference

python code/4_transformer_translation/train.py --variant baseline
python code/4_transformer_translation/translate.py --variant baseline --text '第二 , 综合治理 .'
python code/4_transformer_translation/translate.py --variant baseline --split test
```

`--variant regularized` 选择第二组。省略 `--text` 会翻译指定集合并计算 BLEU。复用已有权重时，将课程的 `task4/commit/result/transformer.pth` 放到 `code/4_transformer_translation/results/baseline/`，将 `task4/commit/result2/transformer.pth` 放到 `results/regularized/`。参见[完整源代码](https://github.com/Accelerator-xm/DP_notebook/tree/main/code/4_transformer_translation)。
