"""总测试的模型与训练过程（课程提供，不要修改）。

你只需要让自己的框架实现下面用到的接口，使这个文件能跑通：

    tp.Tensor(data)
    tp.no_grad()
    tp.reshape(t, shape)
    tp.nn.Module / Linear / ReLU / Conv2d / MaxPool2d / Flatten /
              Sequential / CrossEntropyLoss
    tp.optim.Adam(params, lr)

网络结构、超参、batch 顺序、随机种子全部固定，保证可比。
"""

import numpy as np

import tp
from tp import nn, optim
from mnist import iterate_batches, normalize

EPOCHS = 3
BATCH_SIZE = 128
LR = 1e-3
SEED = 0


def _as_image(x: np.ndarray):
    """uint8 (B,784) -> float32 Tensor (B,28,28,1)。"""
    return tp.reshape(tp.Tensor(normalize(x)), (len(x), 28, 28, 1))


def _normalized_image(xb: np.ndarray):
    """iterate_batches 已标准化，这里只做形状变换。"""
    return tp.reshape(tp.Tensor(xb), (len(xb), 28, 28, 1))


def build_model() -> nn.Module:
    return nn.Sequential(
        nn.Conv2d(1, 8, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(8, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(16 * 7 * 7, 10),
    )


def train_model(ds, epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
                lr: float = LR, seed: int = SEED) -> nn.Module:
    """固定训练过程：Adam + 交叉熵 + 固定 batch 顺序。"""
    model = build_model()
    loss_fn = nn.CrossEntropyLoss()
    opt = optim.Adam(model.parameters(), lr=lr)

    for epoch in range(epochs):
        for xb, yb in iterate_batches(
            ds["x_train"], ds["y_train"], batch_size, shuffle=True, seed=seed + epoch
        ):
            opt.zero_grad()
            logits = model(_normalized_image(xb))
            loss = loss_fn(logits, yb)
            loss.backward()
            opt.step()
    return model


def predict(model: nn.Module, x: np.ndarray) -> np.ndarray:
    with tp.no_grad():
        logits = model(_as_image(x))
    return np.argmax(logits.data, axis=1)


def predict_proba(model: nn.Module, x: np.ndarray) -> np.ndarray:
    """返回 (N,10) 的概率，用于 NLL / ECE 等指标。"""
    with tp.no_grad():
        logits = model(_as_image(x))
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
