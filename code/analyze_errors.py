"""Quantitative analysis of top-1 retrieval errors on Flickr30k test.

For image-to-text errors we measure:
  * how often the wrongly retrieved caption belongs to one of the 10 visually
    nearest neighbour images of the query (excluding the query itself);
  * how often the wrong caption shares enough words with at least one of the
    image's five ground-truth captions (word-level Jaccard).
"""
import argparse
import json
import os
import re
import sys

import numpy as np
import torch
from transformers import CLIPModel, CLIPProcessor

os.environ.setdefault("USE_HUB_KERNELS", "NO")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ImageCache, evaluate_split_cached, load_split

CSV = "data/flickr_annotations_30k.csv"
CACHE = "data/cache"


def words(text):
    return set(re.findall(r"[a-z]+", text.lower()))


def jaccard(a, b):
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = CLIPModel.from_pretrained(args.model_dir, use_kernels=False).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.model_dir)
    df = load_split(CSV, args.split)
    cache = ImageCache(CACHE, args.split)
    res, img_emb, txt_emb, texts, cap_to_img = evaluate_split_cached(
        model, processor, df, cache, device, batch_size=64, compute_map=False)

    sim = (img_emb @ txt_emb.T).numpy()
    n_img = len(df)
    top1 = sim.argmax(axis=1)
    cap_owner = cap_to_img.numpy()
    wrong = cap_owner[top1] != torch.arange(n_img).numpy()
    n_err = int(wrong.sum())

    # image-image visual similarity and rank of the wrongly retrieved caption's owner
    vv = (img_emb.numpy() @ img_emb.numpy().T)
    np.fill_diagonal(vv, -2.0)

    err_idx = [i for i in range(n_img) if wrong[i]]
    vis_top10 = 0
    jac_ge_03 = 0
    jac_ge_05 = 0
    jac_ge_01 = 0
    both = 0
    jac_vals = []
    ranks = []
    for i in err_idx:
        owner = int(cap_owner[top1[i]])
        # rank (1-based) among the other 999 images by visual similarity
        rank = int((vv[i] > vv[i, owner]).sum()) + 1
        ranks.append(rank)
        if rank <= 10:
            vis_top10 += 1
        pred_words = words(texts[int(top1[i])])
        true_sets = [words(c) for c in df["captions"].iloc[i]]
        j = max(jaccard(pred_words, t) for t in true_sets)
        jac_vals.append(j)
        if j >= 0.1:
            jac_ge_01 += 1
        if j >= 0.3:
            jac_ge_03 += 1
        if j >= 0.5:
            jac_ge_05 += 1
        if j >= 0.3 and rank <= 10:
            both += 1

    def frac(x):
        return round(x / max(1, n_err), 4)

    out = {
        "model_dir": args.model_dir,
        "split": args.split,
        "metrics": res,
        "n_images": n_img,
        "i2t_top1_errors": n_err,
        "error_rate": round(n_err / n_img, 4),
        "errors_owner_in_visual_top10": vis_top10,
        "frac_visual_top10": frac(vis_top10),
        "errors_word_jaccard_ge_0.1": jac_ge_01,
        "frac_word_jaccard_ge_0.1": frac(jac_ge_01),
        "errors_word_jaccard_ge_0.3": jac_ge_03,
        "frac_word_jaccard_ge_0.3": frac(jac_ge_03),
        "errors_word_jaccard_ge_0.5": jac_ge_05,
        "frac_word_jaccard_ge_0.5": frac(jac_ge_05),
        "errors_both_visual_and_jaccard": both,
        "frac_both": frac(both),
        "median_owner_visual_rank": int(sorted(ranks)[len(ranks) // 2]) if ranks else None,
        "median_word_jaccard": round(float(sorted(jac_vals)[len(jac_vals) // 2]), 4) if jac_vals else None,
    }
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
