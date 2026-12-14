import csv
import json
import platform
import random
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from data import RESULT, SEED, load_data
from model import ViT

EPOCH = 150
LR = 1e-3
MIN_LR = 1e-5
BATCH_SIZE = 256
NUM_WORKERS = 2


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    loss_func = nn.CrossEntropyLoss()
    correct, count, loss_sum = 0, 0, 0
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        output = model(images)
        loss_sum += loss_func(output, labels).item()
        correct += (output.argmax(1) == labels).sum().item()
        count += len(labels)
    return {'loss': loss_sum / len(loader), 'accuracy': correct / count, 'correct': correct, 'count': count}


def main():
    # 种子与 CPU 线程数是原代码的运行设置，指导书未指定。
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    RESULT.mkdir(parents=True, exist_ok=True)

    # 加载数据
    train_data, test_data = load_data()
    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
    test_loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
    # 定义模型
    model = ViT(dim=256).to(device)
    # 优化器
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.05)
    # 余弦退火学习率调度，每轮结束后更新一次。
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCH, eta_min=MIN_LR)
    # 交叉熵损失函数
    loss_func = nn.CrossEntropyLoss()

    # 保存配置
    config = {'epochs': EPOCH, 'batch_size': BATCH_SIZE, 'lr': LR, 'seed': SEED,
              'num_workers': NUM_WORKERS, 'cpu_threads': 4,
              'image_size': 224, 'patch_size': 16, 'channels': 3, 'num_classes': 10,
              'dim': 256, 'depth': 6, 'heads': 8, 'dim_head': 32,
              'mlp_dim': 512, 'pool': 'cls', 'dropout': 0.0, 'emb_dropout': 0.0,
              'optimizer': 'AdamW', 'weight_decay': 0.05,
              'loss': 'CrossEntropyLoss', 'label_smoothing': 0.0,
              'scheduler': 'CosineAnnealingLR', 'scheduler_t_max': EPOCH, 'min_lr': MIN_LR,
              'mixed_precision': False, 'loss_average': 'batch',
              'dataset_split': 'official',
              'train_size': len(train_data), 'test_size': len(test_data),
              'checkpoint_selection': 'highest official test accuracy, as in the guide example',
              'parameters': sum(p.numel() for p in model.parameters())}
    environment = {'python': platform.python_version(),
                   'pytorch': str(torch.__version__), 'torchvision': str(torchvision.__version__),
                   'numpy': np.__version__, 'cuda_runtime': torch.version.cuda,
                   'device': str(device), 'device_name': torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU',
                   'started_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()}
    for name, data in [('config', config), ('environment', environment)]:
        (RESULT / f'{name}.json').write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(environment, ensure_ascii=False), flush=True)


    best_accuracy = -1.0
    start = time.perf_counter()

    # 记录每轮效果
    with (RESULT / 'history.csv').open('w', newline='') as file:
        # 表头
        writer = csv.DictWriter(file, fieldnames=['epoch', 'step', 'train_loss', 'train_accuracy',
                                                 'test_loss', 'test_accuracy', 'lr', 'seconds'])
        writer.writeheader()

        # 开始训练
        for epoch in range(1, EPOCH + 1):
            model.train()
            loss_sum, correct, count = 0, 0, 0
            for step, (images, labels) in enumerate(train_loader, 1):
                # 加载batch数据
                images, labels = images.to(device), labels.to(device)
                # 清空梯度
                optimizer.zero_grad()
                # 推理
                output = model(images)
                # 计算损失
                loss = loss_func(output, labels)
                # 反向传播计算梯度
                loss.backward()
                # 应用梯度
                optimizer.step()

                # 记录损失、正确率
                loss_sum += loss.item()
                correct += (output.argmax(1) == labels).sum().item()
                count += len(labels)
                if step % 100 == 0:
                    print(f'Epoch {epoch}/{EPOCH} step {step}/{len(train_loader)} '
                          f'loss={loss_sum / step:.4f} accuracy={correct / count:.2%}', flush=True)

            # 记录每轮训练结果
            metrics = evaluate(model, test_loader, device)
            record = {'epoch': epoch, 'step': epoch * len(train_loader),
                      'train_loss': loss_sum / len(train_loader), 'train_accuracy': correct / count,
                      'test_loss': metrics['loss'],
                      'test_accuracy': metrics['accuracy'],
                      'lr': optimizer.param_groups[0]['lr'], 'seconds': time.perf_counter() - start}
            writer.writerow(record)
            file.flush()
            print(json.dumps(record), flush=True)

            # 保存最优模型
            if metrics['accuracy'] > best_accuracy:
                best_accuracy = metrics['accuracy']
                torch.save({'model': model.state_dict(), 'epoch': epoch,
                            'test_accuracy': best_accuracy}, RESULT / 'vit.pth')

            # 更新学习率
            scheduler.step()
    print(f'Training finished in {time.perf_counter() - start:.1f}s', flush=True)


if __name__ == '__main__':
    main()
