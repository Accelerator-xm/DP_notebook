import argparse
import json

import torch
from torch import nn
from torch.utils.data import DataLoader

from data import RESULTS, SEED, prepare_data
from model import PoetryModel
from train import BATCH_SIZE, MODEL_CONFIG, NUM_WORKERS, evaluate

MAX_GEN_LEN = 125


@torch.no_grad()
def generate(model, start_words, ix2word, word2ix, device, max_gen_len=MAX_GEN_LEN, top_k=1):
    """给定首句，用贪心解码或 Top-k 采样生成后续文字。"""

    results = list(start_words)
    input_id = word2ix["<START>"]
    hidden = None
    model.eval()

    with torch.no_grad():
        # 先逐字输入给定句子，之后使用模型自身的预测。
        for i in range(max_gen_len):
            input = torch.tensor([[input_id]], dtype=torch.long, device=device)
            output, hidden = model(input, hidden)

            if i < len(start_words):
                # 逐字输入给定句子
                input_id = word2ix[start_words[i]]
                continue

            # 不允许再次生成开始标记或填充符。
            scores = output[0].clone()
            for token in ("<START>", "</s>"):
                scores[word2ix[token]] = float("-inf")
            if top_k == 1:
                top_index = scores.topk(1).indices.item()
            else:
                values, indices = scores.topk(top_k)
                sampled = torch.multinomial(values.softmax(dim=0), 1)
                top_index = indices[sampled].item()
            w = ix2word[top_index]
            if w == "<EOP>":
                break
            results.append(w)
            # 新生成的字作为下一轮输入
            input_id = top_index

    return "".join(results)


def main():
    parser = argparse.ArgumentParser(description='给定首句，加载训练好的 LSTM 自动续诗。')
    parser.add_argument('--start', help='例如：湖光秋月两相和，')
    parser.add_argument('--padding', choices=['left', 'right'], default='right')
    parser.add_argument('--top-k', type=int, default=1, help='1 为贪心解码，大于 1 时采样。')
    args = parser.parse_args()
    result = RESULTS / args.padding

    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    _, test_data, ix2word, word2ix = prepare_data(args.padding)
    if not 1 <= args.top_k <= len(word2ix) - 2:
        parser.error('--top-k 必须在 1 和词表大小减 2 之间。')
    checkpoint = torch.load(result / 'poetry.pth', map_location=device, weights_only=True)
    model = PoetryModel(len(word2ix), pad_id=word2ix["</s>"], **checkpoint.get('model_config', MODEL_CONFIG)).to(device)
    model.load_state_dict(checkpoint['model'])

    if args.start is not None:
        # 输入测试
        print(generate(model, args.start, ix2word, word2ix, device, top_k=args.top_k))
        return

    # 静态测试
    loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    metrics = evaluate(model, loader, nn.CrossEntropyLoss(ignore_index=word2ix['</s>']), word2ix['</s>'], device)
    metrics.update({'best_epoch': checkpoint['epoch'], 'test_size': len(test_data), 'device': str(device)})
    (result / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n')
    prompts = ['湖光秋月两相和，', '春江花月夜，', '山中一夜雨，', '明月照高楼，', '白云生远岫，']
    samples = [{'prompt': prompt, 'poem': generate(model, prompt, ix2word, word2ix, device, top_k=args.top_k)}
               for prompt in prompts]
    name = 'generated_poems' if args.top_k == 1 else f'generated_poems_top{args.top_k}'
    (result / f'{name}.json').write_text(json.dumps(samples, ensure_ascii=False, indent=2) + '\n')
    sample_text = '\n\n'.join(f'首句：{x["prompt"]}\n{x["poem"]}' for x in samples)
    (result / f'{name}.txt').write_text(sample_text + '\n')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))
    print(sample_text)


if __name__ == '__main__':
    main()
