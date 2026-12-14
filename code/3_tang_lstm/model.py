from torch import nn


class PoetryModel(nn.Module):
    """模型设计"""

    def __init__(self, vocab_size, pad_id, embedding_dim=128, hidden_dim=256,
                 num_layers=2, dropout=0.1):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # 词嵌入
        # vocab_size词表大小，embedding_dim每个词的向量维度
        self.embeddings = nn.Embedding(vocab_size, embedding_dim, padding_idx=pad_id)

        # LSTM 长短期记忆网络
        self.lstm = nn.LSTM(
            embedding_dim,  # 输入维度
            hidden_dim,     # 输出维度
            num_layers=num_layers,   # 2层 LSTM
            dropout=dropout, # 随机失活
            batch_first=True    # 批次放在第一维 (batch_size, seq_len, input_size)
        )

        # 两层全连接 hidden_dim -> embedding_dim -> vocab_size
        self.linear = nn.Sequential(
            nn.Linear(hidden_dim, embedding_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, vocab_size),
        )


    def forward(self, input, hidden=None):

        batch_size, seq_len = input.size()

        # (b, seq_len) -> (batch_size, seq_len, embedding_dim)
        embeds = self.embeddings(input)

        # 构造全0张量
        if hidden is None:
            h_0 = embeds.new_zeros(self.num_layers, batch_size, self.hidden_dim)
            c_0 = embeds.new_zeros(self.num_layers, batch_size, self.hidden_dim)
            hidden = (h_0, c_0)

        # -> (batch_size, seq_len, hidden_dim)
        # output 保存序列中每一个位置的输出，后续用来预测下一个字
        # hidden 包含最后一步的两个状态 (隐藏状态h_n, 细胞状态c_n)
        output, hidden = self.lstm(embeds, hidden)
        # -> (batch_size, seq_len, embedding_dim) -> (batch_size, seq_len, vocab_size)
        output = self.linear(output)

        # 调整形状，用于计算损失
        # -> (batch_size*seq_len, vocab_size)
        output = output.reshape(batch_size * seq_len, -1)

        return output, hidden
