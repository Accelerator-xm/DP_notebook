import argparse
import csv
import json
import math
import platform
import random
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from data import RESULTS, SEED, prepare_data
from model import PoetryModel


BATCH_SIZE = 64
NUM_WORKERS = 2
EPOCH = 25
LR = 0.001
GRAD_CLIP = 1.0
MODEL_CONFIG = {'embedding_dim': 256, 'hidden_dim': 384}


@torch.no_grad()
def evaluate(model, loader, loss_func, pad_id, device):
    model.eval()
    loss_sum, correct, count = 0, 0, 0
    for batch in loader:
        batch = batch.to(device)
        target = batch[:, 1:].reshape(-1)
        output, _ = model(batch[:, :-1])
        loss = loss_func(output, target)
        mask = target != pad_id
        n = mask.sum().item()
        loss_sum += loss.item() * n
        correct += ((output.argmax(1) == target) & mask).sum().item()
        count += n
    return {'loss': loss_sum / count, 'perplexity': math.exp(loss_sum / count),
            'token_accuracy': correct / count, 'tokens': count}


def main():
    parser = argparse.ArgumentParser(description='训练字符级唐诗 LSTM。')
    parser.add_argument('--padding', choices=['left', 'right'], default='right')
    args = parser.parse_args()
    result = RESULTS / args.padding

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    result.mkdir(parents=True, exist_ok=True)

    # 获取数据
    train_data, test_data, _, word2ix = prepare_data(args.padding)
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True,
                              num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False,
                              num_workers=NUM_WORKERS)

    # 初始化模型、优化器、损失函数
    model = PoetryModel(vocab_size=len(word2ix), pad_id=word2ix["</s>"], **MODEL_CONFIG).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    loss_func = nn.CrossEntropyLoss(ignore_index=word2ix["</s>"])

    # 参数保存
    config = {'epochs': EPOCH, 'batch_size': BATCH_SIZE, 'lr': LR, 'seed': SEED,
              'num_workers': NUM_WORKERS, 'cpu_threads': 4,
              'embedding_dim': MODEL_CONFIG['embedding_dim'], 'hidden_dim': MODEL_CONFIG['hidden_dim'],
              'num_layers': model.lstm.num_layers, 'dropout': model.lstm.dropout,
              'optimizer': 'Adam', 'loss': 'CrossEntropyLoss', 'grad_clip': GRAD_CLIP,
              'mixed_precision': False, 'scheduler': None, 'vocab_size': len(word2ix),
              'train_size': len(train_data), 'test_size': len(test_data),
              'padding': args.padding, 'parameters': sum(p.numel() for p in model.parameters())}
    environment = {'conda_env': sys.prefix.split('/')[-1], 'python': platform.python_version(),
                   'pytorch': str(torch.__version__), 'numpy': np.__version__,
                   'cuda_runtime': torch.version.cuda, 'device': str(device),
                   'device_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
                   'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
    for name, data in [('config', config), ('environment', environment)]:
        (result / f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(environment, ensure_ascii=False), flush=True)


    best_loss = float('inf')
    start = time.perf_counter()

    # 记录训练过程
    with (result / 'history.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['epoch', 'step', 'train_loss', 'test_loss', 'test_perplexity', 'test_token_accuracy', 'seconds'])
        writer.writeheader()

        # 开始训练
        for epoch in range(1, EPOCH + 1):
            model.train()
            loss_sum, count = 0, 0
            for step, batch in enumerate(train_loader, 1):
                # 文字序列数据，错位构建输入和目标值
                batch = batch.to(device)
                input = batch[:, :-1]
                target = batch[:, 1:]

                # 输入 batch[:, :-1]
                output, _ = model(input)
                loss = loss_func(output, target.reshape(-1))

                optimizer.zero_grad()
                loss.backward()
                # 梯度裁剪
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

                # 记录损失
                n = (target != word2ix["</s>"]).sum().item()
                loss_sum += loss.item() * n
                count += n
                if step % 100 == 0:
                    print(f'Epoch {epoch}/{EPOCH} step {step}/{len(train_loader)} loss={loss.item():.4f}', flush=True)

            # 每轮评估
            metrics = evaluate(model, test_loader, loss_func, word2ix["</s>"], device)
            record = {'epoch': epoch, 'step': epoch * len(train_loader), 'train_loss': loss_sum / count,
                      'test_loss': metrics['loss'], 'test_perplexity': metrics['perplexity'],
                      'test_token_accuracy': metrics['token_accuracy'], 'seconds': time.perf_counter() - start}
            writer.writerow(record)
            file.flush()
            print(json.dumps(record), flush=True)
            # 保存最优模型
            if metrics['loss'] < best_loss:
                best_loss = metrics['loss']
                torch.save({'model': model.state_dict(), 'model_config': MODEL_CONFIG,
                            'epoch': epoch, 'test': metrics}, result / 'poetry.pth')


if __name__ == '__main__':
    main()
