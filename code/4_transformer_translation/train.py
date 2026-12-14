import argparse
import csv
import json
import math
import platform
import random
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from common import MODEL_CONFIGS, PAD, RESULTS, SEED
from data import TranslationDataset, collate_batch, prepare_data
from model import Transformer


EPOCH = 20
BATCH_SIZE = 64
LR = 0.0003
GRAD_CLIP = 1.0


@torch.no_grad()
def evaluate_loss(model, loader, device):
    model.eval()
    loss_func = nn.CrossEntropyLoss(ignore_index=PAD)
    loss_sum = 0
    for src, trg in loader:
        src, trg = src.to(device), trg.to(device)
        target = trg[:, 1:].reshape(-1)
        output = model(src, trg[:, :-1])
        loss = loss_func(output.reshape(-1, output.size(-1)), target)
        loss_sum += loss.item()

    return loss_sum / len(loader)


def main():
    parser = argparse.ArgumentParser(description='训练中译英 Transformer。')
    parser.add_argument('--variant', choices=MODEL_CONFIGS, default='baseline')
    args = parser.parse_args()
    result = RESULTS / args.variant
    model_config = MODEL_CONFIGS[args.variant]

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train, valid, _, src_vocab, trg_vocab = prepare_data(result)
    train_data = TranslationDataset(train, src_vocab, trg_vocab, max_seq_len=model_config['max_seq_len'])
    valid_data = TranslationDataset(valid, src_vocab, trg_vocab, max_seq_len=model_config['max_seq_len'])
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_batch)
    valid_loader = DataLoader(valid_data, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_batch)

    model = Transformer(len(src_vocab), len(trg_vocab), **model_config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR, betas=(0.9, 0.98), eps=1e-9)
    loss_func = nn.CrossEntropyLoss(ignore_index=PAD)

    # 保存配置
    config = {'epochs': EPOCH, 'batch_size': BATCH_SIZE, 'lr': LR, 'seed': SEED,
              'hidden_dim': model_config['h_dim'], 'ff_dim': model_config['pf_dim'],
              'heads': model_config['n_heads'], 'encoder_layers': model_config['n_layers'],
              'decoder_layers': model_config['n_layers'], 'dropout': model_config['dropout'],
              'max_seq_len': model_config['max_seq_len'],
              'optimizer': 'Adam', 'betas': [0.9, 0.98], 'eps': 1e-9,
              'grad_clip': GRAD_CLIP, 'loss': 'CrossEntropyLoss', 'ignore_index': PAD,
              'initialization': 'normal(0, 0.02)',
              'src_vocab_size': len(src_vocab), 'target_vocab_size': len(trg_vocab),
              'train_pairs': len(train), 'valid_pairs': len(valid),
              'parameters': sum(p.numel() for p in model.parameters())}
    environment = {'python': platform.python_version(), 'pytorch': str(torch.__version__),
                   'numpy': np.__version__, 'cuda_runtime': torch.version.cuda, 'device': str(device),
                   'device_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
                   'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
    for name, data in [('config', config), ('environment', environment)]:
        (result / f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(environment, ensure_ascii=False), flush=True)


    best_loss, best_epoch, global_step = float('inf'), 0, 0
    start = time.perf_counter()

    with (result / 'history.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=['epoch', 'step', 'train_loss', 'valid_loss', 'valid_perplexity', 'lr', 'seconds'])
        writer.writeheader()

        # 开始训练
        for epoch in range(1, EPOCH + 1):
            model.train()
            loss_sum = 0

            for step, (src, trg) in enumerate(train_loader, 1):
                global_step += 1

                src, trg = src.to(device), trg.to(device)
                target = trg[:, 1:].reshape(-1)

                # 计算损失更新梯度
                optimizer.zero_grad()
                output = model(src, trg[:, :-1])
                loss = loss_func(output.reshape(-1, output.size(-1)), target)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                optimizer.step()

                loss_sum += loss.item()
                if step % 100 == 0:
                    print(f'Epoch {epoch}/{EPOCH} step {step}/{len(train_loader)} '
                          f'loss={loss.item():.4f} lr={optimizer.param_groups[0]["lr"]:.7f}', flush=True)

            # 记录训练历史
            valid_loss = evaluate_loss(model, valid_loader, device)
            record = {'epoch': epoch, 'step': global_step, 'train_loss': loss_sum / len(train_loader),
                      'valid_loss': valid_loss, 'valid_perplexity': math.exp(valid_loss),
                      'lr': optimizer.param_groups[0]['lr'], 'seconds': time.perf_counter() - start}
            writer.writerow(record)
            file.flush()
            print(json.dumps(record), flush=True)

            # 保存最优模型
            if valid_loss < best_loss:
                best_loss = valid_loss
                best_epoch = epoch
                torch.save({'model': model.state_dict(), 'model_config': model_config,
                            'direction': 'zh-en', 'src_vocab': src_vocab, 'trg_vocab': trg_vocab,
                            'epoch': epoch, 'valid_loss': valid_loss}, result / 'transformer.pth')


    summary = {'original_planned_epochs': EPOCH, 'completed_epochs': EPOCH,
               'interrupted_during_epoch': None, 'retained_checkpoint_epoch': best_epoch,
               'reported_training_seconds': time.perf_counter() - start}
    (result / 'run_summary.json').write_text(json.dumps(summary, indent=2) + '\n')


if __name__ == '__main__':
    main()
