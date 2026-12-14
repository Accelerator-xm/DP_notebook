import json
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from common import BOS, DATA_DIR, EOS, MAX_SEQ_LEN, PAD, SPECIALS, UNK


def read_pairs(path):
    """
    读取验证集和测试集

    格式：中文行、空行、英文行

    来自文件：
    - Dev-set/Niu.dev.txt
    - Reference-for-evaluation/Niu.test.reference
    """

    # 按行读取
    lines = Path(path).read_text(encoding='utf-8-sig').splitlines()
    # 三行为一个任务，第一行中文，第三行英文
    # 构建列表：
    # [ ('中文1', '英文1'), ('中文2', '英文2'), ...]
    data_list = [(lines[i].strip(), lines[i + 2].strip()) for i in range(0, len(lines), 3)]

    return data_list


def build_vocab(sentences):
    """
    构建词表

    统计文本中全部不同的词和标点
    """
    tokens = set()
    # 逐句按空白切分，再利用集合去重
    for sentence in sentences:
        for token in sentence.split():
            tokens.add(token)
    # 特殊标记固定编号，其余词排序，保证重复构建时编号一致。
    words = SPECIALS + sorted(tokens)
    # 构建词表字典
    return {word: i for i, word in enumerate(words)}


def prepare_data(result):
    """
    整理数据

    主要文件：
    - TM-training-set/chinese.txt	训练中文
    - TM-training-set/english.txt	训练英文
    - Dev-set/Niu.dev.txt	验证集
    - Reference-for-evaluation/Niu.test.reference	测试集
    """

    result.mkdir(parents=True, exist_ok=True)

    # 读取训练集
    train_dir = DATA_DIR / 'TM-training-set'
    zh = (train_dir / 'chinese.txt').read_text(encoding='utf-8-sig').splitlines()
    en = (train_dir / 'english.txt').read_text(encoding='utf-8-sig').splitlines()
    assert len(zh) == len(en)   # 保证行数一致
    # 去除句子首尾空白字符
    train = [(a.strip(), b.strip()) for a, b in zip(zh, en)]

    # 读取验证集和测试集
    valid = read_pairs(DATA_DIR / 'Dev-set' / 'Niu.dev.txt')
    test = read_pairs(DATA_DIR / 'Reference-for-evaluation' / 'Niu.test.reference')

    # 构建中英文词表
    src_vocab = build_vocab(zh for zh, _ in train)
    trg_vocab = build_vocab(en for _, en in train)
    # 保存词表
    for name, vocab in [('src_vocab', src_vocab), ('trg_vocab', trg_vocab)]:
        (result / f'{name}.json').write_text(json.dumps(vocab, ensure_ascii=False, indent=2) + '\n')
    # 记录数据基本信息
    stats = {'train_pairs': len(train), 'valid_pairs': len(valid), 'test_pairs': len(test),
             'src_vocab_size': len(src_vocab), 'target_vocab_size': len(trg_vocab),
             'training_directions': ['zh-en'],
             'max_seq_len': MAX_SEQ_LEN, 'max_content_tokens': MAX_SEQ_LEN - 2,
             'vocab_source': 'training pairs only'}
    (result / 'data_stats.json').write_text(json.dumps(stats, ensure_ascii=False, indent=2) + '\n')

    # 返回训练集，验证集、测试集、中文词表、英文词表
    return train, valid, test, src_vocab, trg_vocab


def encode(sentence, vocab):
    """编码：将句子转换成编号序列"""
    return [vocab.get(token, UNK) for token in sentence.split()]


class TranslationDataset(Dataset):
    """定义一条中译英训练样本"""

    def __init__(self, pairs, src_vocab, trg_vocab, max_seq_len=MAX_SEQ_LEN):

        # 源端和目标端都为 <sos>、<eos> 预留两个位置。
        # max_seq_len：能处理句子Token数
        # 长句截断处理
        max_content_len = max_seq_len - 2
        # 编码
        self.pairs = [(
                encode(zh, src_vocab)[:max_content_len],
                encode(en, trg_vocab)[:max_content_len]
            )for zh, en in pairs]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        """取出一条数据"""
        zh, en = self.pairs[index]
        # 添加 开始 <sos> token、结束 <eos> token
        return (torch.tensor([BOS] + zh + [EOS]),
                torch.tensor([BOS] + en + [EOS]))

def collate_batch(batch):
    """构建批次数据"""
    source, target = zip(*batch)
    # pad_sequence 填充序列，保证所有序列长度一致
    return (pad_sequence(source, batch_first=True, padding_value=PAD),
            pad_sequence(target, batch_first=True, padding_value=PAD))
