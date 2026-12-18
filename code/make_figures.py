"""Analysis and figure generation for the image-text retrieval experiments."""
import argparse
import json
import os
import sys
import textwrap

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import evaluate_split, load_split

DEFAULT_CSV = "data/flickr_annotations_30k.csv"
DEFAULT_IMG = "data/flickr30k-images"

# Try to use a Chinese-capable font if present.
for cand in ["SimSun", "SimHei", "Microsoft YaHei", "Noto Sans CJK SC"]:
    try:
        font_manager.findfont(cand, fallback_to_default=False)
        plt.rcParams["font.sans-serif"] = [cand]
        break
    except Exception:
        continue
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["font.family"] = ["DejaVu Sans", "SimSun"]


def set_headings_font(ax):
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        label.set_fontsize(10)


def plot_bar(metrics, out_path):
    labels = ["I→T R@1", "I→T R@5", "I→T R@10", "T→I R@1", "T→I R@5", "T→I R@10"]
    keys = ["i2t_R@1", "i2t_R@5", "i2t_R@10", "t2i_R@1", "t2i_R@5", "t2i_R@10"]
    names = list(metrics.keys())
    x = np.arange(len(keys))
    width = 0.8 / max(1, len(names))
    fig, ax = plt.subplots(figsize=(8, 3.6), dpi=200)
    for i, name in enumerate(names):
        vals = [metrics[name][k] * 100 for k in keys]
        bars = ax.bar(x + (i - (len(names) - 1) / 2) * width, vals, width, label=name)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.5, f"{v:.1f}", ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Recall (%)")
    ax.set_ylim(0, 100)
    ax.legend(fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def t_sne_plot(img_emb, txt_emb, out_path, max_text=1500, seed=0):
    from sklearn.manifold import TSNE
    rng = np.random.RandomState(seed)
    n_txt = txt_emb.shape[0]
    idx = rng.choice(n_txt, size=min(max_text, n_txt), replace=False)
    img_np = img_emb.numpy()
    txt_np = txt_emb.numpy()[idx]
    feats = np.vstack([img_np, txt_np])
    labels = np.array(["image"] * len(img_np) + ["text"] * len(txt_np))
    ts = TSNE(n_components=2, perplexity=30, random_state=seed, init="pca", learning_rate="auto")
    xy = ts.fit_transform(feats)
    fig, ax = plt.subplots(figsize=(6, 4.8), dpi=200)
    for lab, color, marker, size in [("image", "#1f77b4", ".", 8), ("text", "#ff7f0e", ".", 4)]:
        m = labels == lab
        ax.scatter(xy[m, 0], xy[m, 1], s=size, c=color, marker=marker, alpha=0.5, label=lab)
    ax.legend(fontsize=8)
    ax.set_xticks([])
    ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def wrap_to_width(fig, renderer, label, caption, max_px, prop):
    """Greedy-wrap words so each line fills the available pixel width."""
    words = f"[{label}] {caption}".split()
    lines, line = [], ""
    for word in words:
        candidate = word if not line else line + " " + word
        artist = fig.text(0, 0, candidate, fontproperties=prop)
        width = artist.get_window_extent(renderer).width
        artist.remove()
        if not line or width <= max_px:
            line = candidate
        else:
            lines.append(line)
            line = word
    if line:
        lines.append(line)
    return "\n".join(lines)


def draw_example_grid(items, out_path, figsize=(7.6, 6.1)):
    """Divide the white canvas into four equal quadrants.

    Each quadrant has a top-left caption wrapped to the quadrant width and an
    image centered in the remaining area.
    """
    width_in, height_in = figsize
    fig = plt.figure(figsize=figsize, dpi=200, facecolor="white")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    prop = font_manager.FontProperties(family=["DejaVu Sans", "SimSun"], size=8.0)
    cell_w, cell_h = width_in / 2, height_in / 2
    pad = 0.08
    caption_h = 0.40
    caption_gap = 0.06
    max_text_px = (cell_w - 2 * pad) * fig.dpi
    for k, (img, ok, cap) in enumerate(items):
        row, col = divmod(k, 2)
        cell_bottom = height_in - (row + 1) * cell_h
        cell_top = cell_bottom + cell_h
        text = wrap_to_width(fig, renderer, "正确" if ok else "错误", cap,
                             max_text_px, prop)
        fig.text((col * cell_w + pad) / width_in,
                 (cell_top - pad) / height_in,
                 text, ha="left", va="top", fontproperties=prop,
                 linespacing=1.15)
        image_bottom = cell_bottom + pad
        image_top = cell_top - pad - caption_h - caption_gap
        ax = fig.add_axes([(col * cell_w + pad) / width_in,
                           image_bottom / height_in,
                           (cell_w - 2 * pad) / width_in,
                           (image_top - image_bottom) / height_in])
        ax.imshow(img)
        ax.axis("off")
        ax.set_anchor("C")
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def retrieval_examples(model, processor, df, img_emb, txt_emb, texts, cap_to_img, out_path,
                       device, n=4, seed=1):
    sim = (img_emb @ txt_emb.T).numpy()
    rng = np.random.RandomState(seed)
    top1 = sim.argmax(axis=1)
    correct = np.array([cap_to_img[top1[i]] == i for i in range(len(df))])
    ok_idxs = np.where(correct)[0]
    bad_idxs = np.where(~correct)[0]
    pick = (list(rng.choice(ok_idxs, size=min(2, len(ok_idxs)), replace=False)) +
            list(rng.choice(bad_idxs, size=min(2, len(bad_idxs)), replace=False)))
    from common import load_image
    items = []
    for i in pick:
        img = load_image(os.path.join(DEFAULT_IMG, df["filename"].iloc[i]))
        j = int(top1[i])
        cap = texts[j]
        cap = textwrap.shorten(cap, width=120, placeholder="...")
        items.append((img, cap_to_img[j] == i, cap))
    draw_example_grid(items, out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--image-root", default=DEFAULT_IMG)
    ap.add_argument("--out-dir", default="figures")
    ap.add_argument("--bar-metrics-json", default="", help="JSON of {name: metrics}")
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.model_dir, use_kernels=False).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.model_dir)
    df = load_split(args.csv, args.split)
    res, img_emb, txt_emb, texts, cap_to_img = evaluate_split(
        model, processor, df, args.image_root, device, batch_size=64, compute_map=True)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    with open(os.path.join(args.out_dir, f"{args.split}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    if args.bar_metrics_json:
        with open(args.bar_metrics_json, encoding="utf-8") as f:
            plot_bar(json.load(f), os.path.join(args.out_dir, "bar_metrics.png"))
    t_sne_plot(img_emb, txt_emb, os.path.join(args.out_dir, "tsne.png"))
    retrieval_examples(model, processor, df, img_emb, txt_emb, texts, cap_to_img,
                       os.path.join(args.out_dir, "examples.png"), device)
    print("figures saved to", args.out_dir)


if __name__ == "__main__":
    main()
