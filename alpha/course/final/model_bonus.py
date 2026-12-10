"""总测试加分题：ConvFormer —— 卷积主干 + 自注意力 + 卷积前馈。

课程提供整份网络与 ConvFormer block 的组装；你只需要实现 block 用到的
具体模块：Parameter、LayerNorm、MultiHeadAttention、GELU，以及主测试已有
的 Conv2d / Linear / reshape。

设计参照 CoAtNet（Dai et al., 2021）：浅层用卷积建立局部归纳偏置，深层用
自注意力做全局交互；block 内用“归一化 → 注意力 → 残差 → 归一化 →
卷积/前馈 → 残差”，卷积分支保留局部性，避免纯注意力的注意力塌缩。
"""

from __future__ import annotations

import numpy as np

import tp
from tp import nn, optim
from mnist import normalize

EPOCHS = 3
BATCH_SIZE = 128
LR = 3e-3
SEED = 0

D_MODEL = 16
N_HEADS = 2
D_FF = 32
SIDE = 7
TOKENS = SIDE * SIDE


def _as_image(x: np.ndarray):
    return tp.reshape(tp.Tensor(normalize(x)), (len(x), 28, 28, 1))


def _normalized_image(xb: np.ndarray):
    return tp.reshape(tp.Tensor(xb), (len(xb), 28, 28, 1))


class ConvFormerBlock(nn.Module):
    """pre-norm 的 ConvFormer block：注意力分支 + 卷积前馈分支。"""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, side: int):
        rng = np.random.default_rng(SEED)
        self.pos = nn.Parameter(
            rng.normal(0, 0.02, (1, side * side, d_model)).astype(np.float32)
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiHeadAttention(d_model, n_heads)
        self.norm2 = nn.LayerNorm(d_model)
        self.local = nn.Conv2d(d_model, d_model, 3, padding=1)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.act = nn.GELU()
        self.side = side

    def __call__(self, x):
        b = x.data.shape[0]
        x = tp.add(x, self.pos)

        h = self.norm1(x)
        x = tp.add(x, self.attn(h))

        h = self.norm2(x)
        h = tp.reshape(h, (b, self.side, self.side, D_MODEL))
        h = self.act(self.local(h))
        h = tp.reshape(h, (b, self.side * self.side, D_MODEL))
        h = self.fc2(self.act(self.fc1(h)))
        return tp.add(x, h)


class ConvFormerNet(nn.Module):
    """28x28x1 -> 7x7x32 -> 49 tokens -> ConvFormer block -> 10。"""

    def __init__(self):
        self.stem = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, D_MODEL, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.block = ConvFormerBlock(D_MODEL, N_HEADS, D_FF, SIDE)
        self.head = nn.Linear(TOKENS * D_MODEL, 10)

    def __call__(self, x):
        h = self.stem(x)
        h = tp.reshape(h, (h.data.shape[0], TOKENS, D_MODEL))
        h = self.block(h)
        h = tp.reshape(h, (h.data.shape[0], TOKENS * D_MODEL))
        return self.head(h)


def build_model() -> nn.Module:
    return ConvFormerNet()


def train_model(ds, epochs: int = EPOCHS, batch_size: int = BATCH_SIZE,
                lr: float = LR, seed: int = SEED) -> nn.Module:
    from mnist import iterate_batches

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
    with tp.no_grad():
        logits = model(_as_image(x))
    z = logits.data - logits.data.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)
