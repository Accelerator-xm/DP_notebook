""" Attention、FeedForward、Transformer、ViT 模型"""
import torch
from torch import nn
from einops import rearrange, repeat
from einops.layers.torch import Rearrange


class Attention(nn.Module):
    """ 多头注意力 """

    def __init__(self, dim, heads=8, dim_head=64, dropout=0.):
        super().__init__()
        self.heads = heads  # 头数
        self.scale = dim_head ** -0.5   # 缩放量
        self.norm = nn.LayerNorm(dim)   # 层归一化

        # 构造qkv向量：先得到一个把所有向量拼到一起的向量，计算时再切分
        self.to_qkv = nn.Linear(dim, heads * dim_head * 3, bias=False)
        self.attend = nn.Softmax(dim=-1)    # 对每行向量做Softmax运算
        self.dropout = nn.Dropout(dropout)  # 随机失活（将向量中的元素随机设置为0）

        # 输出层 线性变换 + 随机失活
        self.to_out = nn.Sequential(
            nn.Linear(heads * dim_head, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        x = self.norm(x)

        # 计算完整 qkv，再拆出等宽的 q、k、v；实验中每组宽度为 8*32。
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        # 实验中每组拆成 8 个头，形状为 (b, 8, 197, 32)。
        q, k, v = [rearrange(t, 'b n (h d) -> b h n d', h=self.heads) for t in qkv]

        # attention计算公式，得到每个头的注意力矩阵
        # -> (b, 8, 197, 197)
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale
        attn = self.dropout(self.attend(dots))  # softmax计算
        # -> (b, 8, 197, 32)
        out = torch.matmul(attn, v)

        # 拼接各头，再线性投影回模型宽度 -> (b, 197, 256)
        return self.to_out(rearrange(out, 'b h n d -> b n (h d)'))


class FeedForward(nn.Module):
    """
    前馈神经网络
    采用全连接 MLP
    """

    def __init__(self, dim, hidden_dim, dropout):
        super().__init__()

        # 网络设计
        # 实验中输入为 (b, 197, 256)。
        self.net = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden_dim),     # -> (b, 197, hidden_dim)
            nn.GELU(),  # 激活函数
            nn.Dropout(dropout), # 随机失活
            nn.Linear(hidden_dim, dim),     # -> (b, 197, dim)
            nn.Dropout(dropout) # 随机失活
        )

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    """ Transformer 结构"""
    def __init__(self, dim, depth, heads, dim_head, mlp_dim, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        # 网络设计
        # depth层网络，每层 Attention + FeedForward
        self.layers = nn.ModuleList([
            nn.ModuleList([
                Attention(dim, heads, dim_head, dropout),
                FeedForward(dim, mlp_dim, dropout)
            ]) for _ in range(depth)
        ])

    def forward(self, x):
        for attn, ff in self.layers:
            # 残差连接 + x
            x = attn(x) + x
            x = ff(x) + x
        return self.norm(x)


class ViT(nn.Module):
    """ViT网络"""
    def __init__(self, channels=3,image_size=224, patch_size=16, num_classes=10,
                 dim=512, depth=6, heads=8, mlp_dim=512, pool = 'cls',
                 dropout=0., emb_dropout=0.):
        super().__init__()

        # 图片数据转 变成Transformer能识别的 序列token数据
        # patch数 196个 (3, 16, 16)
        num_patches = (image_size // patch_size) ** 2
        # 每个patch构建成向量，相当于196个token，每个token向量维度为3*16*16
        patch_dim = channels * patch_size ** 2
        # 切分patch，构造token序列
        self.to_patch_embedding = nn.Sequential(
            Rearrange('b c (h p1) (w p2) -> b (h w) (p1 p2 c)', p1=patch_size, p2=patch_size),
            nn.LayerNorm(patch_dim),
            nn.Linear(patch_dim, dim),  # 线性投影到模型宽度 -> (b, 196, dim)
            nn.LayerNorm(dim)
        )
        # 每张图在 patch token 前拼接一个 CLS 向量。
        self.cls_token = nn.Parameter(torch.randn(1, 1, dim))
        self.pool = pool
        # 位置编码 (1, 197, dim) 直接加到对应的 token 上。
        self.pos_embedding = nn.Parameter(torch.randn(1, num_patches + 1, dim))
        self.dropout = nn.Dropout(emb_dropout)
        # Transformer
        self.transformer = Transformer(dim, depth, heads, dim // heads, mlp_dim, dropout)
        # MLP得到分类结果
        self.mlp_head = nn.Linear(dim, num_classes)

    def forward(self, img):
        # 分patch
        x = self.to_patch_embedding(img)    # (b, 196, dim)
        # 拼接cls token
        cls_tokens = repeat(self.cls_token, '1 1 d -> b 1 d', b=x.size(0))
        x = torch.cat((cls_tokens, x), dim=1)   # (b, 197, dim)
        # 融入位置编码
        x = self.dropout(x+self.pos_embedding)
        # 经过transformer层
        x = self.transformer(x)
        # 池化方式：mean表示取均值、cls表示取cls向量
        x = x.mean(dim=1) if self.pool=='mean' else x[:, 0]
        # 全连接输出分类信息
        return self.mlp_head(x)
