"""Precompute CLIP-preprocessed images into uint8 memmap files to speed up experiments.

For each image the CLIPImageProcessor is applied (resize shortest side to 224,
center crop 224, rescale 1/255, normalize). The normalization is then inverted and
stored as uint8 so that training can re-apply the exact same normalization very
cheaply and without decoding JPEGs every epoch.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from PIL import Image
from transformers import CLIPProcessor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_split

CSV = "data/flickr_annotations_30k.csv"
IMG_ROOT = "data/flickr30k-images"
MODEL_DIR = "models/clip-vit-base-patch32"
CACHE_DIR = "data/cache"

MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32).reshape(1, 3, 1, 1)


def build_split(split, processor, batch_size=64):
    df = load_split(CSV, split)
    n = len(df)
    path = os.path.join(CACHE_DIR, f"{split}_imgs_u8.dat")
    mem = np.memmap(path, dtype=np.uint8, mode="w+", shape=(n, 3, 224, 224))
    t0 = time.time()
    for i in range(0, n, batch_size):
        files = df["filename"].iloc[i:i + batch_size].tolist()
        imgs = [Image.open(os.path.join(IMG_ROOT, f)).convert("RGB") for f in files]
        with torch.no_grad():
            pv = processor(images=imgs, return_tensors="pt")["pixel_values"].numpy()
        u8 = np.rint((pv * STD + MEAN) * 255.0).clip(0, 255).astype(np.uint8)
        mem[i:i + len(imgs)] = u8
        if (i // batch_size) % 20 == 0:
            print(f"{split}: {i + len(imgs)}/{n} images, elapsed {time.time() - t0:.0f}s", flush=True)
    mem.flush()
    del mem
    with open(os.path.join(CACHE_DIR, f"{split}_meta.json"), "w", encoding="utf-8") as f:
        json.dump({"filenames": df["filename"].tolist(), "shape": [n, 3, 224, 224]}, f)
    print(f"{split}: done {n} images in {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="train,val,test")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    os.makedirs(CACHE_DIR, exist_ok=True)
    processor = CLIPProcessor.from_pretrained(MODEL_DIR)
    for split in args.splits.split(","):
        build_split(split.strip(), processor, args.batch_size)


if __name__ == "__main__":
    main()
