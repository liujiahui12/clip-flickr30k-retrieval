"""Zero-shot / fine-tuned CLIP retrieval evaluation on Flickr30k."""
import argparse
import json
import os
import sys
import time

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
from transformers import CLIPModel, CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import evaluate_split, load_split

DEFAULT_CSV = "data/flickr_annotations_30k.csv"
DEFAULT_IMG = "data/flickr30k-images"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--image-root", default=DEFAULT_IMG)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--cache-dir", default="")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    model = CLIPModel.from_pretrained(args.model_dir, use_kernels=False).to(device).eval()
    processor = CLIPProcessor.from_pretrained(args.model_dir)

    df = load_split(args.csv, args.split)
    if args.limit:
        df = df.head(args.limit).reset_index(drop=True)
    print(f"{args.split}: {len(df)} images, {sum(len(c) for c in df['captions'])} captions")

    t0 = time.time()
    if args.cache_dir and os.path.exists(os.path.join(args.cache_dir, f"{args.split}_meta.json")):
        from common import evaluate_split_cached
        from common import ImageCache
        cache = ImageCache(args.cache_dir, args.split)
        res, *_ = evaluate_split_cached(model, processor, df, cache, device, batch_size=args.batch_size)
        res["used_cache"] = True
    else:
        res, *_ = evaluate_split(model, processor, df, args.image_root, device, batch_size=args.batch_size)
    res["split"] = args.split
    res["n_images"] = len(df)
    res["model_dir"] = args.model_dir
    res["elapsed_sec"] = round(time.time() - t0, 1)
    res["device"] = str(device)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print("saved", args.output)


if __name__ == "__main__":
    main()
