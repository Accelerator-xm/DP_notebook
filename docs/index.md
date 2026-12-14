# 深度学习 · 实验与笔记

一张图片是像素，模型接收的是张量，训练调整的是参数。把这几件事连起来，比先记住很多模型名称更容易理解深度学习。

四个实验从图像分类走到文本生成。每章都有模型笔记、运行入口和保存的实验记录，可以沿着张量形状读代码，再用曲线和样例检验自己的理解。

## 实验目录

| 实验 | 这次主要理解什么 | 入口 |
| --- | --- | --- |
| 01 · MNIST 卷积网络 | 从灰度图片、张量和批次，到卷积、梯度更新及分类评估 | [进入实验](1_mnist_cnn/index.md) · [查看代码](https://github.com/Accelerator-xm/DP_notebook/tree/main/code/1_mnist_cnn) |
| 02 · CIFAR-10 图像分类 | 把图片切成 token，用自注意力汇总图像特征 | [进入实验](2_cifar10_vit/index.md) · [查看代码](https://github.com/Accelerator-xm/DP_notebook/tree/main/code/2_cifar10_vit) |
| 03 · 唐诗续写 | 用双层 LSTM 预测下一字符，观察填充如何影响续写 | [进入实验](3_tang_lstm/index.md) · [查看代码](https://github.com/Accelerator-xm/DP_notebook/tree/main/code/3_tang_lstm) |
| 04 · Transformer 中译英 | 用因果掩码控制目标端可见范围，用交叉注意力读取原文 | [进入实验](4_transformer_translation/index.md) · [查看代码](https://github.com/Accelerator-xm/DP_notebook/tree/main/code/4_transformer_translation) |

[![MNIST 卷积网络：一张灰度图经过两个卷积块，最后得到十个分类分数。](1_mnist_cnn/assets/architecture.svg)](1_mnist_cnn/assets/architecture.svg)

实验一的网络把一批灰度图变成十类分数，`B` 表示批次大小。
{: .figure-caption }

## 按问题查知识

| 想解决的问题 | 已有解释 |
| --- | --- |
| 图片为什么是 `B × 1 × 28 × 28`？ | [图片、张量与维度](1_mnist_cnn/data.md#tensor-shape) |
| batch、step、epoch 有什么区别？ | [一次训练到底看了多少数据](1_mnist_cnn/data.md#batching) |
| 卷积核如何学到笔画，为什么是 16 / 32 个通道？ | [卷积与特征图](1_mnist_cnn/cnn.md#convolution) |
| 每层的尺寸和 28,938 个参数怎么算？ | [尺寸与参数量](1_mnist_cnn/cnn.md#size-and-parameters) |
| 为什么要 ReLU、池化、展平？ | [激活](1_mnist_cnn/cnn.md#activation) · [池化](1_mnist_cnn/cnn.md#pooling) · [分类层](1_mnist_cnn/cnn.md#classifier) |
| 为什么交叉熵前没有 softmax？ | [分数、概率与损失](1_mnist_cnn/training.md#loss) |
| backward、zero_grad、step 分别做什么？ | [梯度与参数更新](1_mnist_cnn/training.md#update-step) |
| eval 与 no_grad 为什么要一起用？ | [模型模式与梯度记录](1_mnist_cnn/training.md#modes) |
| 准确率很高，还应该看什么？ | [混淆矩阵与分类指标](1_mnist_cnn/evaluation.md#confusion-matrix) |
| 看过很多次的测试集，还算独立测试吗？ | [验证集与泛化](1_mnist_cnn/evaluation.md#generalization) |
| 图像块怎样互相交换信息？ | [ViT 自注意力](2_cifar10_vit/model.md#self-attention) |
| 为什么移动 PAD 会改变同一个首句的续写？ | [LSTM 的填充位置](3_tang_lstm/model.md#padding) |
| 翻译时，解码器如何同时读原文和已有译文？ | [三种注意力](4_transformer_translation/model.md#attention) |
| 译文更短，BLEU 为什么还能上升？ | [匹配精度与长度惩罚](4_transformer_translation/evaluation.md#bleu) |

点开图片可以查看原图。结果页链接到相应的 CSV、JSON 和样例。
