"""Shared utilities for CLIP image-text retrieval experiments."""
import json
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_split(csv_path: str, split: str):
    df = pd.read_csv(csv_path)
    df = df[df["split"] == split].reset_index(drop=True)
    df["captions"] = df["raw"].apply(json.loads)
    return df


def load_image(path: str):
    return Image.open(path).convert("RGB")


CLIP_MEAN = [0.48145466, 0.4578275, 0.40821073]
CLIP_STD = [0.26862954, 0.26130258, 0.27577711]


class ImageCache:
    """uint8 memmap of CLIP-preprocessed (resize+crop) images."""

    def __init__(self, cache_dir, split):
        with open(os.path.join(cache_dir, f"{split}_meta.json"), encoding="utf-8") as f:
            meta = json.load(f)
        self.filenames = meta["filenames"]
        self.shape = tuple(meta["shape"])
        self.array = np.memmap(os.path.join(cache_dir, f"{split}_imgs_u8.dat"),
                               dtype=np.uint8, mode="r", shape=self.shape)

    def pixels(self, indices, device):
        arr = np.stack([self.array[i] for i in indices], axis=0)
        x = torch.from_numpy(arr).to(device).float().div_(255.0)
        mean = torch.tensor(CLIP_MEAN, device=device).view(1, 3, 1, 1)
        std = torch.tensor(CLIP_STD, device=device).view(1, 3, 1, 1)
        return (x - mean) / std


def encode_images(model, processor, paths, device, batch_size=64, use_amp=True):
    """Return L2-normalized image embeddings [N, D] on CPU."""
    feats_all = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(paths), batch_size):
            batch_paths = paths[i:i + batch_size]
            images = [load_image(p) for p in batch_paths]
            inputs = processor(images=images, return_tensors="pt", padding=True)
            pixel_values = inputs["pixel_values"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                vision_out = model.vision_model(pixel_values=pixel_values)
                pooled = vision_out.pooler_output
                feats = model.visual_projection(pooled)
            feats_all.append(F.normalize(feats.float(), p=2, dim=-1).cpu())
    return torch.cat(feats_all, dim=0)


def encode_texts(model, processor, texts, device, batch_size=256, use_amp=True, max_length=77):
    """Return L2-normalized text embeddings [N, D] on CPU."""
    feats_all = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i + batch_size]
            inputs = processor(
                text=batch_texts, return_tensors="pt", padding=True,
                truncation=True, max_length=max_length,
            )
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp and device.type == "cuda"):
                text_out = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
                pooled = text_out.pooler_output
                feats = model.text_projection(pooled)
            feats_all.append(F.normalize(feats.float(), p=2, dim=-1).cpu())
    return torch.cat(feats_all, dim=0)


def retrieval_metrics(img_emb: torch.Tensor, txt_emb: torch.Tensor, cap_to_img: torch.Tensor,
                      ks=(1, 5, 10), compute_map=True):
    """Compute bidirectional retrieval metrics on one split.

    img_emb: [n_img, D] normalized
    txt_emb: [n_cap, D] normalized
    cap_to_img: [n_cap] long, index of the image each caption belongs to
    """
    sim = img_emb @ txt_emb.T  # [n_img, n_cap]
    n_img, n_cap = sim.shape
    max_k = max(ks)
    res = {}

    # image -> text
    k_cap = min(max_k, n_cap)
    top_caps = sim.topk(k_cap, dim=1).indices  # [n_img, k_cap]
    hits = cap_to_img[top_caps] == torch.arange(n_img).unsqueeze(1)
    for k in ks:
        kk = min(k, k_cap)
        res[f"i2t_R@{k}"] = hits[:, :kk].any(dim=1).float().mean().item()

    # text -> image
    k_img = min(max_k, n_img)
    top_imgs = sim.T.topk(k_img, dim=1).indices  # [n_cap, k_img]
    hits_t = top_imgs == cap_to_img.unsqueeze(1)
    for k in ks:
        kk = min(k, k_img)
        res[f"t2i_R@{k}"] = hits_t[:, :kk].any(dim=1).float().mean().item()

    if compute_map:
        # image -> text AP: 5 relevant captions per image
        res["i2t_mAP"] = mean_ap_i2t(sim, cap_to_img)
        res["t2i_mAP"] = mean_ap_t2i(sim, cap_to_img)

    res["avg_R@1"] = 0.5 * (res["i2t_R@1"] + res["t2i_R@1"])
    return res


def mean_ap_i2t(sim: torch.Tensor, cap_to_img: torch.Tensor):
    """Mean average precision for image->text (each image has >=1 relevant captions)."""
    sim_np = sim.numpy()
    n_img = sim_np.shape[0]
    aps = []
    rel = (cap_to_img.unsqueeze(0).numpy() == np.arange(n_img)[:, None])  # [n_img, n_cap] bool
    order = np.argsort(-sim_np, axis=1)
    for i in range(n_img):
        sorted_rel = rel[i][order[i]]
        n_rel = sorted_rel.sum()
        if n_rel == 0:
            continue
        cum = np.cumsum(sorted_rel)
        precisions = cum[sorted_rel] / (np.arange(1, len(sorted_rel) + 1)[sorted_rel])
        aps.append(precisions.mean())
    return float(np.mean(aps))


def mean_ap_t2i(sim: torch.Tensor, cap_to_img: torch.Tensor):
    sim_np = sim.T.numpy()  # [n_cap, n_img]
    n_cap = sim_np.shape[0]
    aps = []
    target = cap_to_img.numpy()
    order = np.argsort(-sim_np, axis=1)
    for j in range(n_cap):
        ranked = order[j]
        pos = np.where(ranked == target[j])[0][0]
        aps.append(1.0 / (pos + 1))
    return float(np.mean(aps))


def evaluate_split(model, processor, df, image_root, device, batch_size=64, compute_map=True):
    paths = [os.path.join(image_root, f) for f in df["filename"].tolist()]
    img_emb = encode_images(model, processor, paths, device, batch_size=batch_size)
    texts = []
    cap_to_img = []
    for idx, caps in enumerate(df["captions"].tolist()):
        for c in caps:
            texts.append(c)
            cap_to_img.append(idx)
    txt_emb = encode_texts(model, processor, texts, device, batch_size=256)
    cap_to_img = torch.tensor(cap_to_img, dtype=torch.long)
    res = retrieval_metrics(img_emb, txt_emb, cap_to_img, compute_map=compute_map)
    return res, img_emb, txt_emb, texts, cap_to_img


def encode_images_cached(model, cache, device, batch_size=64, use_amp=True):
    n = len(cache.filenames)
    feats_all = []
    model.eval()
    with torch.no_grad():
        for i in range(0, n, batch_size):
            idx = list(range(i, min(i + batch_size, n)))
            pixel_values = cache.pixels(idx, device)
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                               enabled=use_amp and device.type == "cuda"):
                vision_out = model.vision_model(pixel_values=pixel_values)
                feats = model.visual_projection(vision_out.pooler_output)
            feats_all.append(F.normalize(feats.float(), p=2, dim=-1).cpu())
    return torch.cat(feats_all, dim=0)


def evaluate_split_cached(model, processor, df, cache, device, batch_size=64, compute_map=True):
    if len(cache.filenames) != len(df):
        raise ValueError("cache split length does not match dataframe")
    if cache.filenames != df["filename"].tolist():
        raise ValueError("cache split order does not match dataframe")
    img_emb = encode_images_cached(model, cache, device, batch_size=batch_size)
    texts = []
    cap_to_img = []
    for idx, caps in enumerate(df["captions"].tolist()):
        for c in caps:
            texts.append(c)
            cap_to_img.append(idx)
    txt_emb = encode_texts(model, processor, texts, device, batch_size=256)
    cap_to_img = torch.tensor(cap_to_img, dtype=torch.long)
    res = retrieval_metrics(img_emb, txt_emb, cap_to_img, compute_map=compute_map)
    return res, img_emb, txt_emb, texts, cap_to_img
