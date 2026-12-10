"""总测试 runner：运行课程提供的模型，测训练时间与测试准确率。

用法：
    python run_final.py --framework path/to/framework --data-dir data
    python run_final.py --framework path/to/framework --quick

framework/ 下应当是一个可导入的 `tp` 包（tp/__init__.py, tp/nn.py, tp/optim.py）。
模型与训练循环在 model.py 中，课程提供，不参与评分。
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import platform
import signal
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from mnist import load_mnist  # noqa: E402

T_REF = 70.0          # 满分训练时间（秒），按参考机（两卷积+两池化）标定
ACC_GATE = 0.96       # 低于此准确率不计分
BANNED = {"torch", "tensorflow", "jax", "keras", "sklearn", "cupy", "mxnet"}

REQUIRED = [
    ("tp", "Tensor"),
    ("tp", "no_grad"),
    ("tp", "reshape"),
    ("tp.nn", "Module"),
    ("tp.nn", "Linear"),
    ("tp.nn", "ReLU"),
    ("tp.nn", "Sequential"),
    ("tp.nn", "CrossEntropyLoss"),
    ("tp.nn", "Conv2d"),
    ("tp.nn", "MaxPool2d"),
    ("tp.nn", "Flatten"),
    ("tp.optim", "Adam"),
]

BONUS_REQUIRED = [
    ("tp", "add"),
    ("tp.nn", "Parameter"),
    ("tp.nn", "LayerNorm"),
    ("tp.nn", "MultiHeadAttention"),
    ("tp.nn", "GELU"),
]


def cpu_name() -> str:
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def classification_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                           proba: np.ndarray | None = None) -> dict:
    """top-1、macro-F1、最差类召回、balanced accuracy，可选 NLL/ECE/top-2。"""
    n_classes = 10
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (y_true, y_pred), 1)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1)
    predicted = cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp), where=predicted > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros_like(tp), where=(precision + recall) > 0)

    metrics = {
        "top1": float(np.mean(y_pred == y_true)),
        "macro_f1": float(np.mean(f1)),
        "balanced_acc": float(np.mean(recall[support > 0])),
        "worst_recall": float(np.min(recall[support > 0])),
        "per_class_recall": [float(x) for x in recall],
        "confusion": cm.tolist(),
    }
    if proba is not None:
        true_p = np.clip(proba[np.arange(len(y_true)), y_true], 1e-12, 1.0)
        metrics["nll"] = float(-np.mean(np.log(true_p)))
        conf = proba.max(axis=1)
        pred_p = proba.argmax(axis=1)
        bins = np.linspace(0, 1, 16)
        ece = 0.0
        for lo, hi in zip(bins[:-1], bins[1:]):
            sel = (conf >= lo) & ((conf < hi) if hi < 1 else (conf <= hi))
            if sel.any():
                ece += sel.mean() * abs((pred_p[sel] == y_true[sel]).mean() - conf[sel].mean())
        metrics["ece"] = float(ece)
    return metrics


def score_of(metrics: dict, seconds: float) -> dict:
    """A = 0.5 top-1 + 0.3 macro-F1 + 0.2 最差类召回。"""
    top1 = metrics["top1"]
    composite = 0.5 * top1 + 0.3 * metrics["macro_f1"] + 0.2 * metrics["worst_recall"]
    speed = min(1.0, T_REF / max(seconds, 1e-3))
    total = 0.0 if top1 < ACC_GATE else 100.0 * (0.7 * composite + 0.3 * speed)
    return {
        "top1": top1,
        "composite": composite,
        "seconds": seconds,
        "speed_score": speed,
        "score": total,
        "gate_pass": top1 >= ACC_GATE,
    }


def check_api(required=None) -> None:
    missing = []
    for mod_name, attr in (required or REQUIRED):
        mod = importlib.import_module(mod_name)
        if not hasattr(mod, attr):
            missing.append(f"{mod_name}.{attr}")
    if missing:
        raise RuntimeError("框架缺少接口: " + ", ".join(missing))


def check_banned(before: set[str]) -> None:
    newly = {name.split(".")[0] for name in set(sys.modules) - before}
    used = newly & BANNED
    if used:
        raise RuntimeError(f"提交里加载了禁用库: {sorted(used)}")


class _Timeout:
    def __init__(self, seconds: int):
        self.seconds = seconds

    def __enter__(self):
        if self.seconds > 0 and hasattr(signal, "SIGALRM"):
            signal.alarm(self.seconds)
        return self

    def __exit__(self, *exc):
        if self.seconds > 0 and hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        return False


def run_once(model_mod, ds, repeats: int, timeout: int):
    rows = []
    for r in range(repeats):
        t0 = time.perf_counter()
        with _Timeout(timeout):
            model = model_mod.train_model(ds)
        train_s = time.perf_counter() - t0

        pred = np.asarray(model_mod.predict(model, ds["x_test"])).reshape(-1)
        if pred.shape[0] != len(ds["y_test"]):
            raise ValueError(f"predict 返回 {pred.shape[0]} 个标签，期望 {len(ds['y_test'])}")
        if not np.issubdtype(pred.dtype, np.integer) and not np.allclose(pred, np.round(pred)):
            raise ValueError("predict 必须返回整数标签")
        y_true = ds["y_test"].astype(np.int64)
        proba = None
        if hasattr(model_mod, "predict_proba"):
            proba = np.asarray(model_mod.predict_proba(model, ds["x_test"]))
            if proba.shape != (len(y_true), 10):
                raise ValueError(f"predict_proba 形状 {proba.shape}，期望 {(len(y_true), 10)}")
        metrics = classification_metrics(y_true, pred.astype(np.int64), proba)
        rows.append({"run": r + 1, "seconds": train_s, "metrics": metrics})
    rows.sort(key=lambda x: x["seconds"])
    return rows[len(rows) // 2], rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--framework", required=True,
                    help="包含 tp/ 包的目录（该目录会加入 sys.path）")
    ap.add_argument("--data-dir", default=os.path.join(HERE, "data"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--quick", action="store_true", help="小数据冒烟测试，不计分")
    ap.add_argument("--bonus", action="store_true", help="额外运行 Transformer 加分题")
    ap.add_argument("--no-download", action="store_true")
    ap.add_argument("--json", default="")
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.framework))
    before = set(sys.modules)
    check_api()
    import model as model_mod  # noqa: E402  课程提供的模型
    check_banned(before)

    ds = load_mnist(args.data_dir, download=not args.no_download,
                    val_size=10000 if not args.quick else 1000)
    if args.quick:
        rng = np.random.default_rng(0)
        limits = {"x_train": 3000, "y_train": 3000, "x_val": 1000,
                  "y_val": 1000, "x_test": 1000, "y_test": 1000}
        for key, limit in limits.items():
            idx = rng.choice(len(ds[key]), size=min(limit, len(ds[key])), replace=False)
            ds[key] = ds[key][idx]

    median, rows = run_once(model_mod, ds, args.repeats, args.timeout)
    result = score_of(median["metrics"], median["seconds"])
    result.update({
        "runs": rows,
        "metrics": median["metrics"],
        "repeats": args.repeats,
        "t_ref": T_REF,
        "acc_gate": ACC_GATE,
        "quick": args.quick,
        "machine": {
            "cpu": cpu_name(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
    })

    print(f"CPU       {result['machine']['cpu']}")
    print(f"NumPy     {np.__version__}   Python {platform.python_version()}")
    print(f"训练集    {len(ds['x_train'])}   验证集 {len(ds['x_val'])}   测试集 {len(ds['x_test'])}")
    print("")
    print(f"{'run':>4} {'seconds':>10} {'top1':>8} {'macroF1':>9} {'worstR':>8}")
    for row in result["runs"]:
        m = row["metrics"]
        print(f"{row['run']:>4} {row['seconds']:>10.3f} {m['top1']:>8.4f} "
              f"{m['macro_f1']:>9.4f} {m['worst_recall']:>8.4f}")
    print("")
    m = result["metrics"]
    print(f"top-1 准确率    {m['top1']:.4f}")
    print(f"macro-F1        {m['macro_f1']:.4f}")
    print(f"balanced acc    {m['balanced_acc']:.4f}")
    print(f"最差类召回      {m['worst_recall']:.4f}   （各类召回 " +
          " ".join(f"{x:.2f}" for x in m["per_class_recall"]) + "）")
    if "nll" in m:
        print(f"NLL             {m['nll']:.4f}   （随机猜测 {np.log(10):.4f}）")
        print(f"ECE             {m['ece']:.4f}")
    print("")
    print(f"训练时间(中位)  {result['seconds']:.3f} s   （满分线 {T_REF:.0f} s）")
    print(f"综合准确率 A    {result['composite']:.4f}   = 0.5 top1 + 0.3 macroF1 + 0.2 worstR")
    print(f"速度得分        {result['speed_score']:.3f}")
    print(f"总分            {result['score']:.1f} / 100" +
          ("" if result["gate_pass"] else f"   （top-1 低于 {ACC_GATE:.0%}，不计分）"))

    if args.bonus:
        check_api(BONUS_REQUIRED)
        bonus_before = set(sys.modules)
        import model_bonus as bonus_mod  # noqa: E402
        check_banned(bonus_before)
        bmedian, brows = run_once(bonus_mod, ds, 1, args.timeout)
        bm = bmedian["metrics"]
        bsec = bmedian["seconds"]
        if bm["top1"] >= 0.98 and bsec <= 300:
            points = 5
        elif bm["top1"] >= 0.977 and bsec <= 300:
            points = 3
        else:
            points = 0
        result["bonus"] = {
            "seconds": bsec,
            "metrics": bm,
            "points": points,
            "runs": brows,
        }
        print("")
        print(f"加分题 top-1   {bm['top1']:.4f}   训练 {bsec:.1f} s   得分 +{points}")
        print(f"含加分总分     {result['score'] + points:.1f} / 105")

    if args.quick:
        print("\n[quick] 小数据冒烟测试，结果不代表最终得分。")
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
