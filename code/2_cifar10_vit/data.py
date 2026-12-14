from pathlib import Path
from torchvision import datasets, transforms

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / 'data'
RESULT = ROOT / 'results'
# 分类
CLASSES = ('plane', 'car', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck')
# 随机种子，便于复现
SEED = 42


def load_data():
    """加载数据集"""

    # 训练集数据处理（数据扩充，训练集多样化）
    train_transform = transforms.Compose([
        # 随机裁剪 + 缩放为224×224
        transforms.RandomResizedCrop(224),
        # 随机水平反转
        transforms.RandomHorizontalFlip(),
        # 转张量
        transforms.ToTensor(),
        # 标准化 (x-mean)/std
        transforms.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616)
        )
    ])

    # 测试集数据处理
    test_transform = transforms.Compose([
        # 放大为 256×256
        transforms.Resize(256),
        # 中心裁剪为 224×224（保证测试集一致）
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            (0.4914, 0.4822, 0.4465),
            (0.2470, 0.2435, 0.2616)
        )
    ])

    # 加载数据集（首次下载）
    train = datasets.CIFAR10(DATA_DIR, train=True, download=True, transform=train_transform)
    test = datasets.CIFAR10(DATA_DIR, train=False, download=False, transform=test_transform)
    return train, test
