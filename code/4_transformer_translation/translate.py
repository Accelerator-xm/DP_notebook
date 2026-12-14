import argparse
import json

import torch
from sacrebleu.metrics import BLEU
from torch.nn.utils.rnn import pad_sequence

from data import encode, prepare_data
from common import BOS, EOS, MODEL_CONFIGS, PAD, RESULTS
from model import Transformer, make_src_mask, make_trg_mask

MAX_GEN_LEN = 100
INFERENCE_BATCH_SIZE = 16


@torch.no_grad()
def translate_batch(sentences, model, src_vocab, trg_vocab, device, max_len=MAX_GEN_LEN):
    """中文词表编码输入，逐词贪心生成英文，遇到 <eos> 停止。"""
    model.eval()

    batch = len(sentences)
    max_content_len = model.encoder.pe.num_embeddings - 2

    # 编码器输出
    src = pad_sequence([torch.tensor([BOS] + encode(s, src_vocab)[:max_content_len] + [EOS])
                        for s in sentences], batch_first=True, padding_value=PAD).to(device)
    src_mask = make_src_mask(src)
    memory = model.encoder(src, src_mask)

    # 翻译从 BOS 开始
    target = torch.full((batch, 1), BOS, dtype=torch.long, device=device)
    # 表记是否完成
    finished = torch.zeros(batch, dtype=torch.bool, device=device)

    # 循环输出翻译
    for _ in range(max_len):
        output = model.decoder(target, memory, src_mask, make_trg_mask(target))

        logits = model.fc(output[:, -1])
        # 填充和起始标记禁止输出
        logits[:, [PAD, BOS]] = -float('inf')
        # 贪心取最大值
        tokens = logits.argmax(-1)
        # 已完成 token强制换成 EOS
        tokens = torch.where(finished, EOS, tokens)
        # 拼接输出
        # 已完成翻译 补EOS
        target = torch.cat((target, tokens.unsqueeze(1)), dim=1)
        # 更新 finished
        finished = finished | (tokens == EOS)
        # 全部完成即结束
        if finished.all():
            break

    outputs = target.tolist()
    # word2ix -> ix2word
    ix2word = {index: word for word, index in trg_vocab.items()}

    results = []
    for row in outputs:
        # 去除BOS和EOS
        ids = row[1:]
        if EOS in ids:
            ids = ids[:ids.index(EOS)]
        # 编号序列解码成句子
        results.append(' '.join(ix2word[index] for index in ids))
    return results


def main():
    parser = argparse.ArgumentParser(description='中译英；中文使用课程数据同样的空格分词格式。')
    parser.add_argument('--text', help='输入已分词中文，例如：中国 是 一个 国家 .')
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--variant', choices=MODEL_CONFIGS, default='baseline')
    args = parser.parse_args()
    result_dir = RESULTS / args.variant

    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    # 读取权重
    checkpoint = torch.load(result_dir / 'transformer.pth', map_location=device, weights_only=True)
    # 读取词表
    src_vocab, trg_vocab = checkpoint['src_vocab'], checkpoint['trg_vocab']
    model_config = checkpoint.get('model_config', MODEL_CONFIGS[args.variant])
    model = Transformer(len(src_vocab), len(trg_vocab), **model_config).to(device)
    model.load_state_dict(checkpoint['model'])

    if args.text is not None:
        # 动态翻译
        print(translate_batch([args.text], model, src_vocab, trg_vocab, device)[0])
        return

    # 静态固定测试
    _, valid, test, _, _ = prepare_data(result_dir)
    pairs = valid if args.split == 'valid' else test
    metrics = {'split': args.split, 'pairs': len(pairs), 'best_epoch': checkpoint['epoch'],
               'decoding': 'greedy', 'max_gen_len': MAX_GEN_LEN, 'device': str(device),
               'directions': {}}

    sources = [zh for zh, _ in pairs]
    references = [en for _, en in pairs]

    # 批量翻译
    hypotheses = []
    for start in range(0, len(sources), INFERENCE_BATCH_SIZE):
        hypotheses.extend(translate_batch(sources[start:start + INFERENCE_BATCH_SIZE],
                                           model, src_vocab, trg_vocab, device))
        print(f'zh-en: {len(hypotheses)}/{len(sources)}', flush=True)

    # 评估
    bleu = BLEU(tokenize='none', lowercase=False, effective_order=False)
    result = bleu.corpus_score(hypotheses, [references])

    # 结果保存
    metrics['directions']['zh-en'] = {'bleu4': result.score, 'signature': str(bleu.get_signature()),
                                      'precisions': result.precisions, 'brevity_penalty': result.bp,
                                      'meets_requirement': result.score > 14}
    prefix = f'{args.split}_zh-en'
    (result_dir / f'{prefix}_hyp.txt').write_text('\n'.join(hypotheses) + '\n')
    (result_dir / f'{prefix}_ref.txt').write_text('\n'.join(references) + '\n')
    with (result_dir / f'{prefix}_translations.jsonl').open('w') as file:
        for index, (src, ref, hyp) in enumerate(zip(sources, references, hypotheses)):
            file.write(json.dumps({'index': index, 'source': src, 'reference': ref, 'hypothesis': hyp}, ensure_ascii=False) + '\n')
    metrics['meets_requirement'] = result.score > 14
    output_name = 'metrics.json' if args.split == 'test' else 'valid_metrics.json'
    (result_dir / output_name).write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
