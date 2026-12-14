from pathlib import Path
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / 'results'
DATA_FILE = ROOT / 'data' / 'tang.npz'
SEED = 42


def prepare_data(padding='right'):
    datas = np.load(DATA_FILE, allow_pickle=True)

    data = datas["data"]
    # 对完整序列去重，保留首次出现的顺序。
    _, indices = np.unique(data, axis=0, return_index=True)
    data = data[np.sort(indices)]

    ix2word = datas["ix2word"].item()
    word2ix = datas["word2ix"].item()

    data = torch.from_numpy(data).long()

    # 左填充沿用原序列。右填充先移除 PAD，再统一从右侧补齐。
    if padding == 'right':
        pad_id = word2ix["</s>"]
        data = pad_sequence(
            [row[row != pad_id] for row in data],
            batch_first=True, padding_value=pad_id
        )

    # 按保存顺序取前 90% 训练，最后 10% 留给逐轮评估。
    train_size = int(len(data) * 0.9)

    train_data = data[:train_size]
    test_data = data[train_size:]

    return train_data, test_data, ix2word, word2ix
