#!/usr/bin/env python3
"""Three measured rows of qwen4_ep_5090.json: step time, throughput, memory."""
import argparse
import matplotlib.pyplot as plt

STEP = [610.773, 638.439, 324.103]
TOK_PG = [1676.56, 1603.91, 3159.49]
TOK_GLOBAL = 3207.82
MEM = [4885.13, 5711.15, 3301.79]
LABELS = ["1 GPU", "DDP x2", "EP x2"]
COLORS = ["#78909c", "#0d47a1", "#2e7d32"]


def panel(ax, vals, title, subtitle, fmt, ylim, note=None):
    xs = range(len(vals))
    ax.bar(xs, vals, width=0.55, color=COLORS, edgecolor="#263238", linewidth=0.4, zorder=2)
    for x, v in zip(xs, vals):
        ax.text(x, v + ylim * 0.012, fmt.format(v), ha="center", va="bottom",
                fontsize=8.5, weight="bold", color="#263238", zorder=3)
    if note:
        ax.text(note[0], note[1], note[2], ha="center", va="bottom", fontsize=8, color="#0d47a1")
    ax.set_xticks(list(xs))
    ax.set_xticklabels(LABELS, fontsize=9)
    ax.set_ylim(0, ylim)
    ax.set_title(title, fontsize=10.5, weight="bold", color="#212121", pad=16)
    ax.text(0.5, 1.015, subtitle, transform=ax.transAxes, ha="center", va="bottom",
            fontsize=8, color="#546e7a")
    ax.grid(axis="y", color="#cfd8dc", linewidth=0.6, alpha=0.7, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="07_measured.png")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.4))
    fig.patch.set_facecolor("#fbfbfd")
    for ax in axes:
        ax.set_facecolor("#fbfbfd")

    panel(axes[0], STEP, "Step time, ms",
          "+27.6 ms all-reduce  ·  -286.7 ms expert shard (-47%)", "{:.0f} ms", 800)
    panel(axes[1], TOK_PG, "Throughput, tok/s",
          "per GPU  ·  DDP sums to global throughput", "{:.0f}", 3900,
          note=(1, 1800, f"global {TOK_GLOBAL:.0f} (x2)"))
    panel(axes[2], MEM, "Peak memory, MiB",
          "DDP +826 MiB  ·  EP -1583 MiB (-27%)", "{:.0f} MiB", 6600)

    fig.suptitle("Two RTX 5090 · Qwen4-shaped MoE (256 experts, top-8) · median of 10 steps",
                 fontsize=11.5, weight="bold", color="#212121", y=0.99)
    plt.tight_layout(rect=(0, 0, 1, 0.9))
    plt.savefig(args.out, dpi=220, bbox_inches="tight")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
