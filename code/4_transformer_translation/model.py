import math

import torch
from torch import nn
from torch.nn import functional as F
from einops import rearrange, repeat

from common import MAX_SEQ_LEN, PAD

class MultiHeadAttentionLayer(nn.Module):
    """带掩码多头注意力"""
    def __init__(self, h_dim, n_heads, dropout):
        super().__init__()

        # h_dim: token的维度

        self.n_heads = n_heads  # 头数
        self.head_dim = h_dim // n_heads    # 每个头的维度

        # 拼接一起的q、k、v
        self.fc_q = nn.Linear(h_dim, h_dim)
        self.fc_k = nn.Linear(h_dim, h_dim)
        self.fc_v = nn.Linear(h_dim, h_dim)
        self.dropout = nn.Dropout(dropout)

        # 全连接输出层
        self.fc_o = nn.Linear(h_dim, h_dim)


    def forward(self, query, key, value, mask):
        # 按每个头各自拆分出q、k、v
        qkv = [self.fc_q(query), self.fc_k(key), self.fc_v(value)]
        q, k, v = [rearrange(t, 'b n (h d) -> b h n d', h=self.n_heads) for t in qkv]

        # attention计算公式，得到每个头的注意力矩阵
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.head_dim)
        # 掩码
        if mask is not None:
            scores = scores.masked_fill(~mask, float('-inf'))

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        out = torch.matmul(attn, v)

        return self.fc_o(rearrange(out, 'b h n d -> b n (h d)'))


class PositionwiseFeedforwardLayer(nn.Module):
    """MLP前向传播"""

    def __init__(self, h_dim, pf_dim, dropout):
        super().__init__()
        self.fc_1 = nn.Linear(h_dim, pf_dim)
        self.fc_2 = nn.Linear(pf_dim, h_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.fc_2(self.dropout(torch.relu(self.fc_1(x))))


class EncoderLayer(nn.Module):
    """
    Encoder 层
    多头自注意力和 FFN，每个模块之后都有残差连接与归一化
    """

    def __init__(self, h_dim, n_heads, pf_dim, dropout):
        super().__init__()
        # 多头自注意力
        self.attention = MultiHeadAttentionLayer(h_dim, n_heads, dropout)
        self.dropout = nn.Dropout(dropout)
        # 层归一化
        self.attn_layer_norm = nn.LayerNorm(h_dim)
        # 前向传播 FFN
        self.ffn = PositionwiseFeedforwardLayer(h_dim, pf_dim, dropout)
        self.ff_layer_norm = nn.LayerNorm(h_dim)


    def forward(self, src, src_mask):
        src = src + self.dropout(self.attention(src, src, src, src_mask))
        src = self.attn_layer_norm(src)
        return self.ff_layer_norm(src + self.dropout(self.ffn(src)))


class DecoderLayer(nn.Module):
    """
    Decoder 层
    每一层比 Encoder 多一个交叉注意力模块
    """

    def __init__(self, h_dim, n_heads, pf_dim, dropout):
        super().__init__()
        # 自注意力
        self.self_attn = MultiHeadAttentionLayer(h_dim, n_heads, dropout)
        self.self_attn_layer_norm = nn.LayerNorm(h_dim)
        # 交叉注意力
        self.cross_attn = MultiHeadAttentionLayer(h_dim, n_heads, dropout)
        self.cross_attn_layer_norm = nn.LayerNorm(h_dim)
        # FFN
        self.ffn = PositionwiseFeedforwardLayer(h_dim, pf_dim, dropout)
        self.ff_layer_norm = nn.LayerNorm(h_dim)

        self.dropout = nn.Dropout(dropout)

    def forward(self, trg, memory, src_mask, trg_mask):
        trg = self.self_attn_layer_norm(trg + self.dropout(self.self_attn(trg, trg, trg, trg_mask)))
        trg = self.cross_attn_layer_norm(trg + self.dropout(self.cross_attn(trg, memory, memory, src_mask)))
        return self.ff_layer_norm(trg + self.dropout(self.ffn(trg)))


class Encoder(nn.Module):
    """编码器"""

    def __init__(self, vocab_size, h_dim, pf_dim, n_heads, n_layers, dropout,
                 max_seq_len=MAX_SEQ_LEN):
        super().__init__()

        # 词嵌入
        self.word_embeddings = nn.Embedding(vocab_size, h_dim, padding_idx=PAD)
        # 位置编码
        self.pe = nn.Embedding(max_seq_len, h_dim)
        self.scale = math.sqrt(h_dim)
        self.dropout = nn.Dropout(dropout)
        # n_layers个EncoderLayer层
        self.layers = nn.ModuleList([EncoderLayer(h_dim, n_heads, pf_dim, dropout) for _ in range(n_layers)])

    def forward(self, src, src_mask):
        pos = torch.arange(src.size(1), device=src.device)
        x = self.dropout(self.word_embeddings(src) * self.scale + self.pe(pos))
        for layer in self.layers:
            x = layer(x, src_mask)
        return x


class Decoder(nn.Module):
    """解码器"""

    def __init__(self, vocab_size, h_dim, pf_dim, n_heads, n_layers, dropout,
                 max_seq_len=MAX_SEQ_LEN):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, h_dim, padding_idx=PAD)
        self.pe = nn.Embedding(max_seq_len, h_dim)
        self.scale = math.sqrt(h_dim)
        self.dropout = nn.Dropout(dropout)
        # n_layers个DecoderLayer层
        self.layers = nn.ModuleList([DecoderLayer(h_dim, n_heads, pf_dim, dropout) for _ in range(n_layers)])

    def forward(self, trg, memory, src_mask, trg_mask):
        pos = torch.arange(trg.size(1), device=trg.device)
        x = self.dropout(self.word_embeddings(trg) * self.scale + self.pe(pos))
        for layer in self.layers:
            x = layer(x, memory, src_mask, trg_mask)
        return x


def make_src_mask(src):
    """
    填充掩码
    填充字段不参与注意力计算
    """
    return (src != PAD).unsqueeze(1).unsqueeze(2)


def make_trg_mask(trg):
    """
    填充掩码 + 因果掩码
    生成阶段不能看后续答案
    """
    causal = torch.ones(trg.size(1), trg.size(1), dtype=torch.bool, device=trg.device).tril()
    return (trg != PAD).unsqueeze(1).unsqueeze(2) & causal


class Transformer(nn.Module):
    def __init__(self, src_vocab_size, target_vocab_size, h_dim=256, pf_dim=512, n_heads=4, n_layers=3,
                 dropout=0.1, max_seq_len=MAX_SEQ_LEN):
        super().__init__()

        self.encoder = Encoder(src_vocab_size, h_dim, pf_dim, n_heads, n_layers, dropout, max_seq_len)
        self.decoder = Decoder(target_vocab_size, h_dim, pf_dim, n_heads, n_layers, dropout, max_seq_len)
        self.fc = nn.Linear(h_dim, target_vocab_size)

        # 参数初始化
        for parameter in self.parameters():
            if parameter.dim() > 1:
                nn.init.normal_(parameter, mean=0.0, std=0.02)
        nn.init.zeros_(self.encoder.word_embeddings.weight[PAD])
        nn.init.zeros_(self.decoder.word_embeddings.weight[PAD])

    def forward(self, src, trg):
        src_mask = make_src_mask(src)
        memory = self.encoder(src, src_mask)
        return self.fc(self.decoder(trg, memory, src_mask, make_trg_mask(trg)))
