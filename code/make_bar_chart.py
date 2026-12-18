import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = "."
SUMMARY = os.path.join(ROOT, "results", "summary.json")
OUT = os.path.join(ROOT, "figures", "bar_r1.png")

ORDER = [
    ("zero_shot", "Zero-shot"),
    ("text_infonce_lr1e6", "Text-only\n(lr=1e-6)"),
    ("text_sigmoid", "Text-only\n(Sigmoid)"),
    ("lastblock_infonce", "LastBlock\n(2 ep)"),
    ("lastblock_infonce_e4", "LastBlock\n(4 ep)"),
    ("last2block_infonce", "Last2Block\n(2 ep)"),
]


def main():
    with open(SUMMARY, encoding="utf-8") as f:
        summary = json.load(f)
    by_key = {item["key"]: item for item in summary}
    labels, i2t, t2i = [], [], []
    for key, label in ORDER:
        if key not in by_key:
            continue
        m = by_key[key]["metrics"]
        labels.append(label)
        i2t.append(m["i2t_R@1"] * 100)
        t2i.append(m["t2i_R@1"] * 100)
    x = np.arange(len(labels))
    w = 0.36
    fig, ax = plt.subplots(figsize=(8.2, 3.2), dpi=200)
    b1 = ax.bar(x - w / 2, i2t, w, label="Image → Text R@1", color="#4C78A8")
    b2 = ax.bar(x + w / 2, t2i, w, label="Text → Image R@1", color="#F58518")
    for bars in (b1, b2):
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.6,
                    f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("R@1 (%)", fontsize=10)
    ax.tick_params(axis="y", labelsize=9)
    ax.set_ylim(0, 100)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(fontsize=8, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.02), frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, bbox_inches="tight")
    plt.close(fig)
    print("saved", OUT)


if __name__ == "__main__":
    main()
