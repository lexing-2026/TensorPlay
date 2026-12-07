#!/usr/bin/env python3
"""Communication budget ruler + efficiency model (EP vs DP weak scaling)."""
import argparse
import matplotlib.pyplot as plt
import numpy as np

BREAKEVEN_MIB = 48.0    # L * B: 4 layers * 1.5e7 B/s
EP_MSG_MIB = 2.0        # per-collective message, EP
DP_STEP_MIB = 880.8     # gradient bytes per step, DDP


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="07_budget.png")
    args = ap.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.4), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#fbfbfd")

    # --- left: message size vs latency break-even, log scale ---
    ax = axes[0]
    ax.set_facecolor("#fbfbfd")
    ax.set_xscale("log")
    ax.set_xlim(1, 1400)
    ax.set_ylim(0, 3)
    ax.axvspan(1, BREAKEVEN_MIB, color="#e8f5e9", alpha=0.9, zorder=0)
    ax.axvspan(BREAKEVEN_MIB, 1400, color="#e3f2fd", alpha=0.5, zorder=0)
    ax.axvline(BREAKEVEN_MIB, color="#546e7a", ls="--", lw=1.2, zorder=1)
    ax.scatter([EP_MSG_MIB], [1.9], s=170, color="#2e7d32", edgecolor="#1b5e20", zorder=3)
    ax.scatter([DP_STEP_MIB], [1.9], s=170, color="#0d47a1", edgecolor="#0d47a1", zorder=3)
    ax.annotate("EP: 2 MiB per collective\n(12 collectives -> 18 MiB/step)", xy=(EP_MSG_MIB, 1.9),
                xytext=(3.5, 2.55), fontsize=8, color="#1b5e20", ha="left",
                arrowprops=dict(arrowstyle="->", color="#2e7d32", lw=1.0))
    ax.annotate("DP: 881 MB per step\n(one giant message)", xy=(DP_STEP_MIB, 1.9),
                xytext=(120, 1.35), fontsize=8, color="#0d47a1", ha="left",
                arrowprops=dict(arrowstyle="->", color="#0d47a1", lw=1.0))
    ax.text(BREAKEVEN_MIB * 1.04, 2.92, "latency break-even  L·B ≈ 48 MB", fontsize=8, color="#546e7a",
            ha="left", style="italic")
    ax.text(2.2, 0.55, "small message:\ndelay-bound\n(each collective pays ~1.5 ms)", fontsize=8, color="#2e7d32")
    ax.text(150, 0.55, "large message:\nbandwidth-bound\n(line rate decides)", fontsize=8, color="#0d47a1")
    ax.set_xlabel("bytes per message (MiB, log scale)", fontsize=9)
    ax.set_xticks([1, 10, 100, 1000])
    ax.set_xticklabels(["1", "10", "100", "1000"], fontsize=8)
    ax.set_yticks([])
    ax.set_title("Where the bytes sit vs where latency starts to bite", fontsize=10, weight="bold", color="#212121")
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)

    # --- right: efficiency model, measured points at P=2 ---
    ax = axes[1]
    ax.set_facecolor("#fbfbfd")
    ps = np.array([2, 4, 8])
    ep = np.array([94.2, 89.1, 80.3])
    dp = np.array([95.7, 93.7, 92.7])
    ax.plot(ps, dp, "-o", color="#0d47a1", lw=1.6, ms=6, label="DP weak scaling")
    ax.plot(ps, ep, "-s", color="#2e7d32", lw=1.6, ms=6, label="EP, C = 18.7 ms held")
    ax.axhline(91.7, color="#0d47a1", ls=":", lw=1.1)
    ax.text(7.9, 91.9, "DP ceiling 91.7%", fontsize=7.5, color="#0d47a1", ha="right",
            bbox=dict(facecolor="#fbfbfd", edgecolor="none", pad=1.2))
    ax.scatter([2], [95.7], s=170, facecolor="none", edgecolor="#0d47a1", lw=1.5, zorder=4)
    ax.scatter([2], [94.2], s=170, facecolor="none", edgecolor="#2e7d32", lw=1.5, zorder=4)
    ax.text(2, 97.6, "measured", fontsize=7.5, color="#455a64", ha="center", style="italic")
    ax.set_ylim(72, 100)
    ax.set_xlim(1.4, 8.6)
    ax.set_xticks(ps)
    ax.set_xticklabels(["P=2", "P=4", "P=8"], fontsize=9)
    ax.set_ylabel("speedup efficiency  T/(T+extra)  %", fontsize=9)
    ax.set_title("Efficiency is an accounting identity, not a tuning knob", fontsize=10, weight="bold", color="#212121")
    ax.grid(color="#cfd8dc", linewidth=0.6, alpha=0.7)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8)
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")

    fig.suptitle("Two ways to spend the network: DP ships 881 MB once, EP ships 18 MiB in 12 small messages",
                 fontsize=11.5, weight="bold", color="#212121", y=1.0)
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(args.out, dpi=220, bbox_inches="tight")
    print(f"saved to {args.out}")


if __name__ == "__main__":
    main()
