# 02 · 用 ViT 给 CIFAR-10 图片分类

实验一用[卷积核](../1_mnist_cnn/cnn.md#convolution)逐层提取笔画特征。本章把彩色图片切成 196 个小块，让每个块通过自注意力读取其他块的信息，最后用一个专门的 CLS token 汇总全图。输出仍是每张图的十个分类分数。

| 先读哪一页 | 主要问题 | 对应代码 |
| --- | --- | --- |
| [图像分块与注意力](model.md) | 从 224 × 224 到 197 个 token，Q、K、V 的形状怎样变化 | `data.py`、`model.py` |
| [训练结果与误分类](evaluation.md) | 为什么最高准确率和最低损失出现在两轮，猫和狗被错分了多少次 | `train.py`、`evaluate.py` |

## 实验设置

| 项目 | 设置 |
| --- | --- |
| 数据 | CIFAR-10 官方训练集 50,000 张、测试集 10,000 张，原图为 32 × 32 RGB |
| 预处理 | 训练用随机缩放裁剪和水平翻转。测试先缩放至 256 × 256，再中心裁剪至 224 × 224。两边使用相同的 RGB 通道标准化 |
| 模型 | ViT 从零训练，3,410,698 个参数。编码器 6 层，模型宽度 256，8 个注意力头 |
| 训练 | 150 轮，批大小 256，AdamW，权重衰减 0.05，学习率由 0.001 随余弦调度下降 |
| 结果 | 第 124 轮保存权重，官方测试集准确率 **87.23%**（8,723 / 10,000） |

## 运行 Demo

从仓库根目录运行。已有课程的 `deeplearn` 环境时可直接使用。首次运行会自动下载 CIFAR-10 到 `code/2_cifar10_vit/data/`。

```bash
python -m pip install -r code/2_cifar10_vit/requirements.txt
python code/2_cifar10_vit/train.py
python code/2_cifar10_vit/evaluate.py
```

训练和测评把结果写到 `code/2_cifar10_vit/results/`。复用课程权重时，将 `task2/commit/result/vit.pth` 复制到这里，再运行 `evaluate.py`。参见[完整源代码](https://github.com/Accelerator-xm/DP_notebook/tree/main/code/2_cifar10_vit)。
