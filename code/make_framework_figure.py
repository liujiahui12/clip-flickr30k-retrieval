"""Draw the dual-encoder + contrastive-learning framework illustration."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "DejaVu Sans"
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(8.3, 3.57), dpi=220)
ax.set_xlim(0, 10)
ax.set_ylim(0, 4.3)
ax.axis("off")


def box(x, y, w, h, text, fc, fontsize=9.2):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.08",
                       linewidth=1.2, edgecolor="#333333", facecolor=fc)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fontsize, color="#111111", linespacing=1.15)
    return p


def arrow(x1, y1, x2, y2, color="#555555"):
    a = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=11,
                        linewidth=1.25, color=color)
    ax.add_patch(a)


# image branch
box(0.15, 3.35, 2.9, 0.62, "Input image", "#dbeafe")
box(0.15, 2.25, 2.9, 0.62, "Image encoder (ViT-B/32)", "#bfdbfe")
box(0.15, 1.15, 2.9, 0.62, "Image embedding v (512-d)\nL2-normalized", "#bfdbfe")
arrow(1.6, 3.35, 1.6, 2.87)
arrow(1.6, 2.25, 1.6, 1.77)

# text branch
box(6.95, 3.35, 2.9, 0.62, "Input caption", "#fde68a")
box(6.95, 2.25, 2.9, 0.62, "Text encoder (Transformer)", "#fcd34d")
box(6.95, 1.15, 2.9, 0.62, "Text embedding u (512-d)\nL2-normalized", "#fcd34d")
arrow(8.4, 3.35, 8.4, 2.87)
arrow(8.4, 2.25, 8.4, 1.77)

# similarity matrix
box(3.6, 1.55, 2.8, 1.35, "", "#f3f4f6")
ax.text(5.0, 2.72, "Similarity matrix  S = V U$^{T}$ / τ", ha="center", va="center", fontsize=8.5)
cell = 0.22
x0, y0 = 4.32, 1.62
for i in range(4):
    for j in range(4):
        col = "#ef4444" if i == j else "#cbd5e1"
        ax.add_patch(plt.Rectangle((x0 + j * cell, y0 + (3 - i) * cell), cell, cell,
                                   facecolor=col, edgecolor="white", linewidth=0.8))
ax.text(5.0, 1.40, "diagonal = matched pairs (positives)", ha="center", va="center",
        fontsize=7.5, color="#374151")
arrow(3.05, 1.46, 3.6, 1.95)
arrow(6.95, 1.46, 6.4, 1.95)

# loss
box(3.4, 0.25, 3.2, 0.62, "Symmetric InfoNCE loss", "#e5e7eb", fontsize=9.2)
ax.text(5.0, 0.02, "L = -½[ CE(S, labels) + CE(S$^{T}$, labels) ]", ha="center",
        va="bottom", fontsize=8)
arrow(5.0, 1.55, 5.0, 0.87)

# improvement annotation
ax.text(0.15, 0.34, "Improvement (E5–E7)", fontsize=8.4, color="#1b5e20",
        fontweight="bold", ha="left", va="center")
ax.text(0.15, 0.13, "fine-tune text + last 1–2 vision blocks", fontsize=7.4,
        color="#2e7d32", ha="left", va="center")
ax.text(9.85, 0.05, "temperature τ = 0.07 (learnable)", fontsize=7.5,
        color="#4b5563", ha="right", va="bottom")

fig.tight_layout(pad=0.2)
out = "figures/framework.png"
os.makedirs(os.path.dirname(out), exist_ok=True)
fig.savefig(out, bbox_inches="tight", facecolor="white")
print("saved", out)
