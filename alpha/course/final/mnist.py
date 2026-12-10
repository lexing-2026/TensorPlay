"""MNIST 数据接口（总测试用）

只依赖 NumPy。数据格式为标准 IDX，返回 uint8 图像与 int64 标签，
训练/验证/测试的划分在加载时固定，避免不同人用不同划分。

目录结构（root 下）：
    train-images-idx3-ubyte.gz
    train-labels-idx1-ubyte.gz
    t10k-images-idx3-ubyte.gz
    t10k-labels-idx1-ubyte.gz

用法：
    from mnist import load_mnist, iterate_batches
    ds = load_mnist("data")
    for xb, yb in iterate_batches(ds["x_train"], ds["y_train"], 128):
        ...
"""

from __future__ import annotations

import gzip
import os
import struct
import urllib.request

import numpy as np

BASE_URL = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FALLBACK_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"

FILES = {
    "x_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "x_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}

MEAN = 0.1307
STD = 0.3081


def _fetch(name: str, root: str) -> str:
    path = os.path.join(root, name)
    if os.path.exists(path):
        return path
    os.makedirs(root, exist_ok=True)
    last_err = None
    for base in (BASE_URL, FALLBACK_URL):
        try:
            urllib.request.urlretrieve(base + name, path + ".part")
            os.replace(path + ".part", path)
            return path
        except Exception as exc:  # 网络失败时尝试下一个镜像
            last_err = exc
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")
    raise RuntimeError(
        f"无法下载 {name}（{last_err}）。请手动放到 {path}，"
        f"或执行: curl -LO {BASE_URL}{name}"
    )


def _read_idx(path: str) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic = struct.unpack(">I", f.read(4))[0]
        ndim = magic & 0xFF
        dims = [struct.unpack(">I", f.read(4))[0] for _ in range(ndim)]
        data = np.frombuffer(f.read(), dtype=np.uint8)
    expected = int(np.prod(dims))
    if data.size != expected:
        raise ValueError(f"{path}: 读到 {data.size} 个字节，期望 {expected}")
    return data.reshape(dims)


def load_mnist(
    root: str = "data",
    download: bool = True,
    val_size: int = 10000,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """返回固定划分的数据字典。

    x_*: uint8, (N, 784)，0–255，未归一化
    y_*: int64, (N,)

    训练集 60000 中按 seed 固定切出 val_size 作验证集，其余作训练集；
    官方 10000 测试集只用于最终打分。
    """
    paths = {}
    for key, name in FILES.items():
        paths[key] = _fetch(name, root) if download else os.path.join(root, name)
        if not os.path.exists(paths[key]):
            raise FileNotFoundError(
                f"缺少 {paths[key]}；把四个 .gz 文件放进 {root}/，或允许 download=True"
            )

    x_all = _read_idx(paths["x_train"]).reshape(-1, 28 * 28)
    y_all = _read_idx(paths["y_train"]).astype(np.int64)
    x_test = _read_idx(paths["x_test"]).reshape(-1, 28 * 28)
    y_test = _read_idx(paths["y_test"]).astype(np.int64)

    if not (len(x_all) == len(y_all) and len(x_test) == len(y_test)):
        raise ValueError("图像与标签数量不一致")

    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(x_all))
    val_size = min(val_size, len(x_all) - 1)
    val_idx, train_idx = idx[:val_size], idx[val_size:]

    return {
        "x_train": x_all[train_idx],
        "y_train": y_all[train_idx],
        "x_val": x_all[val_idx],
        "y_val": y_all[val_idx],
        "x_test": x_test,
        "y_test": y_test,
    }


def normalize(x: np.ndarray) -> np.ndarray:
    """uint8 -> float32，按 MNIST 全局均值方差标准化。"""
    return (np.asarray(x, dtype=np.float32) / 255.0 - MEAN) / STD


def iterate_batches(
    x: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool = True,
    seed: int = 0,
    normalize_inputs: bool = True,
):
    """按 batch 迭代，产出 (float32 (B,784), int64 (B,))。"""
    x = np.asarray(x)
    y = np.asarray(y)
    n = len(x)
    order = np.arange(n)
    if shuffle:
        order = np.random.default_rng(seed).permutation(n)
    for start in range(0, n, batch_size):
        sel = order[start:start + batch_size]
        xb = x[sel]
        if normalize_inputs:
            xb = normalize(xb)
        else:
            xb = xb.astype(np.float32) / 255.0
        yield xb, y[sel].astype(np.int64)
