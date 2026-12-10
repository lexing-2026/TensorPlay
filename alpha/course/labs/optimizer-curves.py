"""L09 随堂实验：三条经典曲线上的优化器收敛速度。

用法:
    python optimizer-curves.py
    python optimizer-curves.py --plot optimizer-curves.png

脚本比较 SGD、Momentum、Adam。每个优化器用一组固定的稳定学习率，
记录到达 ||x - x*|| < 1e-3 的步数；图的上排是距离的对数曲线，
下排是等高线上的轨迹。这里比较的是“同一函数、同一预算下的实际速度”，
不是“同一学习率”的对照。
"""

import argparse
from dataclasses import dataclass

import numpy as np


def quadratic(p):
    x, y = p
    return 0.5 * (100.0 * x * x + y * y)


def quadratic_grad(p):
    x, y = p
    return np.array([100.0 * x, y])


def rosenbrock(p):
    x, y = p
    return (1.0 - x) ** 2 + 100.0 * (y - x * x) ** 2


def rosenbrock_grad(p):
    x, y = p
    return np.array([-2.0 * (1.0 - x) - 400.0 * x * (y - x * x),
                     200.0 * (y - x * x)])


def beale(p):
    x, y = p
    a = 1.5 - x + x * y
    b = 2.25 - x + x * y * y
    c = 2.625 - x + x * y * y * y
    return a * a + b * b + c * c


def beale_grad(p):
    x, y = p
    a = 1.5 - x + x * y
    b = 2.25 - x + x * y * y
    c = 2.625 - x + x * y * y * y
    return np.array([
        2.0 * a * (y - 1.0) + 2.0 * b * (y * y - 1.0)
        + 2.0 * c * (y * y * y - 1.0),
        2.0 * x * (a + 2.0 * b * y + 3.0 * c * y * y),
    ])


class SGD:
    def __init__(self, x, lr):
        self.x = np.array(x, dtype=float)
        self.lr = lr

    def step(self, grad):
        self.x -= self.lr * grad


class Momentum:
    def __init__(self, x, lr, beta=0.9):
        self.x = np.array(x, dtype=float)
        self.lr = lr
        self.beta = beta
        self.v = np.zeros_like(self.x)

    def step(self, grad):
        self.v = self.beta * self.v + grad
        self.x -= self.lr * self.v


class Adam:
    def __init__(self, x, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.x = np.array(x, dtype=float)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = np.zeros_like(self.x)
        self.v = np.zeros_like(self.x)
        self.t = 0

    def step(self, grad):
        self.t += 1
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * grad
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * grad * grad
        mhat = self.m / (1.0 - self.beta1 ** self.t)
        vhat = self.v / (1.0 - self.beta2 ** self.t)
        self.x -= self.lr * mhat / (np.sqrt(vhat) + self.eps)


@dataclass
class Case:
    name: str
    f: object
    grad: object
    x0: np.ndarray
    xstar: np.ndarray
    steps: int
    settings: dict
    xlim: tuple
    ylim: tuple


CASES = [
    Case(
        "二次 · κ=100", quadratic, quadratic_grad,
        np.array([1.0, 1.0]), np.zeros(2), 1000,
        {"SGD": 0.01, "Momentum": 0.01, "Adam": 0.02},
        (-1.4, 1.4), (-1.4, 1.4),
    ),
    Case(
        "Rosenbrock", rosenbrock, rosenbrock_grad,
        np.array([-1.2, 1.0]), np.ones(2), 9000,
        {"SGD": 0.002, "Momentum": 0.002, "Adam": 0.01},
        (-1.8, 2.2), (-1.0, 3.0),
    ),
    Case(
        "Beale", beale, beale_grad,
        np.zeros(2), np.array([3.0, 0.5]), 2000,
        {"SGD": 0.02, "Momentum": 0.01, "Adam": 0.02},
        (-1.0, 5.0), (-2.0, 2.5),
    ),
]


def run(case, opt_cls, lr, target=1e-3):
    opt = opt_cls(case.x0, lr)
    history = [opt.x.copy()]
    reached = None
    for t in range(case.steps + 1):
        if np.linalg.norm(opt.x - case.xstar) < target:
            reached = t
            break
        opt.step(case.grad(opt.x))
        history.append(opt.x.copy())
    return reached, np.asarray(history)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot", metavar="PNG", help="输出完整图：收敛曲线 + 等高线轨迹")
    parser.add_argument("--slide-plot", metavar="PNG", help="输出幻灯片版：仅上排收敛曲线")
    args = parser.parse_args()

    for case in CASES:
        print(f"\n{case.name}  起点 {case.x0}  最优点 {case.xstar}")
        print(f"{'优化器':10s} {'lr':>8s} {'步数':>8s} {'最终距离':>10s}")
        for label, cls in [("SGD", SGD), ("Momentum", Momentum), ("Adam", Adam)]:
            reached, history = run(case, cls, case.settings[label])
            dist = np.linalg.norm(history[-1] - case.xstar)
            steps = str(reached) if reached is not None else f">{case.steps}"
            print(f"{label:10s} {case.settings[label]:8.4f} {steps:>8s} {dist:10.2e}")

    if args.plot:
        import matplotlib.pyplot as plt

        plt.rcParams.update({
            "font.family": "Noto Sans CJK SC",
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 200,
        })
        colors = {"SGD": "#6b7280", "Momentum": "#d97706", "Adam": "#0f766e"}
        fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.0),
                                 gridspec_kw={"height_ratios": [1.0, 1.15]})

        for col, case in enumerate(CASES):
            ax_top, ax_bottom = axes[0, col], axes[1, col]
            for label, cls in [("SGD", SGD), ("Momentum", Momentum), ("Adam", Adam)]:
                _, history = run(case, cls, case.settings[label])
                dist = np.maximum(
                    np.linalg.norm(history - case.xstar, axis=1), 1e-10)
                ax_top.plot(np.arange(len(dist)), dist, color=colors[label],
                            lw=1.6, label=label)
                ax_bottom.plot(history[:, 0], history[:, 1], color=colors[label],
                               lw=1.2, alpha=0.85)

            ax_top.set_yscale("log")
            ax_top.set_ylim(1e-4, 10.0)
            ax_top.set_xlim(0, case.steps)
            ax_top.axhline(1e-3, color="#9ca3af", lw=0.8, ls="--")
            ax_top.set_title(case.name, fontsize=11, loc="left")
            ax_top.set_ylabel("到最优点的距离")
            ax_top.set_xlabel("迭代步数")
            if col == 0:
                ax_top.legend(frameon=False, fontsize=9)

            xs = np.linspace(case.xlim[0], case.xlim[1], 220)
            ys = np.linspace(case.ylim[0], case.ylim[1], 220)
            X, Y = np.meshgrid(xs, ys)
            Z = np.array([[case.f(np.array([x, y])) for x in xs] for y in ys])
            levels = np.geomspace(max(Z.max() * 1e-4, 1e-6), Z.max(), 8)
            ax_bottom.contour(X, Y, Z, levels=levels, colors="#b6bcc8", linewidths=0.7)
            ax_bottom.scatter(*case.x0, s=18, color="#111827", marker="o", zorder=5)
            ax_bottom.scatter(*case.xstar, s=80, color="#111827", marker="*", zorder=6)
            ax_bottom.set_xlim(case.xlim)
            ax_bottom.set_ylim(case.ylim)
            ax_bottom.set_xlabel("x")
            ax_bottom.set_ylabel("y")
            ax_bottom.set_aspect("auto")

        fig.tight_layout()
        fig.savefig(args.plot, bbox_inches="tight")
        print(f"\n图已写入 {args.plot}")

    if args.slide_plot:
        import matplotlib.pyplot as plt

        plt.rcParams.update({
            "font.family": "Noto Sans CJK SC",
            "axes.unicode_minus": False,
            "figure.dpi": 160,
            "savefig.dpi": 200,
        })
        colors = {"SGD": "#6b7280", "Momentum": "#d97706", "Adam": "#0f766e"}
        fig, axes = plt.subplots(1, 3, figsize=(13.2, 7.4))
        for ax, case in zip(axes, CASES):
            for label, cls in [("SGD", SGD), ("Momentum", Momentum), ("Adam", Adam)]:
                _, history = run(case, cls, case.settings[label])
                dist = np.maximum(
                    np.linalg.norm(history - case.xstar, axis=1), 1e-10)
                ax.plot(np.arange(len(dist)), dist, color=colors[label],
                        lw=1.8, label=label)
            ax.set_yscale("log")
            ax.set_ylim(1e-4, 10.0)
            ax.set_xlim(0, case.steps)
            ax.axhline(1e-3, color="#9ca3af", lw=0.8, ls="--")
            ax.set_title(case.name, fontsize=15, loc="left")
            ax.set_xlabel("迭代步数", fontsize=12)
            ax.set_ylabel("到最优点的距离", fontsize=12)
            ax.grid(axis="y", color="#e5e7eb", lw=0.6)
        axes[0].legend(frameon=False, fontsize=11)
        fig.tight_layout()
        fig.savefig(args.slide_plot, bbox_inches="tight")
        print(f"图已写入 {args.slide_plot}")


if __name__ == "__main__":
    main()
