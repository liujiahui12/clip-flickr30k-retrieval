"""Generate a compact 2x2 grid of qualitative retrieval examples."""
import os
import textwrap

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.font_manager import FontProperties
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ImageCache, evaluate_split_cached, load_split

MODEL_DIR = "results/ft_lastblock_infonce_e4/best"
CSV = "data/flickr_annotations_30k.csv"
IMG_ROOT = "data/flickr30k-images"
CACHE_DIR = "data/cache"
OUT = "figures/examples_grid.png"

plt.rcParams["font.family"] = ["DejaVu Sans", "SimSun"]
plt.rcParams["axes.unicode_minus"] = False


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


def draw_grid(items, out_path, figsize=(7.6, 6.1)):
    """Divide the white canvas into four equal quadrants.

    Each quadrant has a top-left caption wrapped to the quadrant width and an
    image centered in the remaining area.
    """
    width_in, height_in = figsize
    fig = plt.figure(figsize=figsize, dpi=200, facecolor="white")
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    prop = FontProperties(family=["DejaVu Sans", "SimSun"], size=8.0)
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


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(MODEL_DIR, use_kernels=False).to(device).eval()
    processor = CLIPProcessor.from_pretrained(MODEL_DIR)
    df = load_split(CSV, "test")
    cache = ImageCache(CACHE_DIR, "test")
    res, img_emb, txt_emb, texts, cap_to_img = evaluate_split_cached(
        model, processor, df, cache, device, batch_size=64, compute_map=False)
    sim = (img_emb @ txt_emb.T).numpy()
    top1 = sim.argmax(axis=1)
    correct = np.array([cap_to_img[top1[i]] == i for i in range(len(df))])
    rng = np.random.RandomState(3)
    ok_idx = list(rng.choice(np.where(correct)[0], size=2, replace=False))
    bad_idx = list(rng.choice(np.where(~correct)[0], size=2, replace=False))
    picks = [(i, True) for i in ok_idx] + [(i, False) for i in bad_idx]

    from common import load_image
    items = []
    for i, ok in picks:
        img = load_image(os.path.join(IMG_ROOT, df["filename"].iloc[i]))
        j = int(top1[i])
        cap = texts[j]
        cap = textwrap.shorten(cap, width=120, placeholder="...")
        items.append((img, ok, cap))
    draw_grid(items, OUT)
    print("saved", OUT)


if __name__ == "__main__":
    main()
