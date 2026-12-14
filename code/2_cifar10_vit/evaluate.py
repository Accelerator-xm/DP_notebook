import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import RESULT, load_data
from model import ViT


BATCH_SIZE = 256
NUM_WORKERS = 2


@torch.no_grad()
def main():
    # 指导书未指定 CPU 线程数，沿用原代码设置。
    torch.set_num_threads(4)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    _, test_data = load_data()

    # 加载测试集
    loader = DataLoader(test_data, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)

    # 加载最优模型
    model = ViT(dim=256).to(device)
    checkpoint = torch.load(RESULT / 'vit.pth', map_location=device, weights_only=True)
    model.load_state_dict(checkpoint['model'])

    # 评测
    model.eval()
    loss_func = torch.nn.CrossEntropyLoss()
    labels, predictions, probabilities = [], [], []
    loss_sum = 0
    for images, target in loader:
        images, device_target = images.to(device), target.to(device)
        output = model(images)
        loss_sum += loss_func(output, device_target).item()
        probs = output.softmax(1).cpu()
        labels.extend(target.tolist())
        predictions.extend(output.argmax(1).cpu().tolist())
        probabilities.extend(probs.max(1).values.tolist())

    # 混淆矩阵、各类召回率、F1 和结果文件
    labels, predictions = np.asarray(labels), np.asarray(predictions)
    confusion = np.zeros((10, 10), dtype=np.int64)
    np.add.at(confusion, (labels, predictions), 1)
    recall = confusion.diagonal() / confusion.sum(1)
    precision = confusion.diagonal() / np.maximum(confusion.sum(0), 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    metrics = {'test_accuracy': float((labels == predictions).mean()),
               'correct': int((labels == predictions).sum()), 'test_size': len(labels),
               'test_loss': loss_sum / len(loader), 'loss_average': 'batch', 'dataset_split': 'official',
               'best_epoch': checkpoint['epoch'], 'checkpoint_test_accuracy': checkpoint['test_accuracy'],
               'macro_f1': float(f1.mean()), 'per_class_recall': recall.tolist(),
               'meets_requirement': bool((labels == predictions).mean() > 0.8),
               'device': str(device)}
    np.savez(RESULT / 'predictions.npz', labels=labels, predictions=predictions,
             probabilities=probabilities, confusion=confusion)
    (RESULT / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
