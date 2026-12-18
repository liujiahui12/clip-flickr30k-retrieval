"""Fine-tune CLIP on Flickr30k image-caption pairs with a contrastive loss."""
import argparse
import csv
import json
import os
import random
import sys
import time

import os

os.environ.setdefault("USE_HUB_KERNELS", "NO")

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import CLIPModel, CLIPProcessor, get_cosine_schedule_with_warmup

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ImageCache, evaluate_split, evaluate_split_cached, load_image, load_split,
                    set_seed)

DEFAULT_CSV = "data/flickr_annotations_30k.csv"
DEFAULT_IMG = "data/flickr30k-images"
DEFAULT_CACHE = "data/cache"


class CachedCaptionDataset(Dataset):
    def __init__(self, df):
        self.captions = df["captions"].tolist()

    def __len__(self):
        return len(self.captions)

    def __getitem__(self, idx):
        return idx, random.choice(self.captions[idx])


class CachedCollator:
    def __init__(self, cache, processor, max_length=77):
        self.cache = cache
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch):
        idxs = [b[0] for b in batch]
        texts = [b[1] for b in batch]
        pixel_values = self.cache.pixels(idxs, torch.device("cpu"))
        text_inputs = self.processor(text=texts, return_tensors="pt", padding=True,
                                     truncation=True, max_length=self.max_length)
        return {"pixel_values": pixel_values,
                "input_ids": text_inputs["input_ids"],
                "attention_mask": text_inputs["attention_mask"]}


class CaptionDataset(Dataset):
    def __init__(self, df, image_root):
        self.records = [
            (os.path.join(image_root, fn), caps)
            for fn, caps in zip(df["filename"].tolist(), df["captions"].tolist())
        ]

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        path, caps = self.records[idx]
        return load_image(path), random.choice(caps)


class ClipCollator:
    """Top-level callable so DataLoader workers on Windows can pickle it."""

    def __init__(self, processor, max_length=77):
        self.processor = processor
        self.max_length = max_length

    def __call__(self, batch):
        images = [b[0] for b in batch]
        texts = [b[1] for b in batch]
        return self.processor(images=images, text=texts, return_tensors="pt",
                              padding=True, truncation=True, max_length=self.max_length)


def configure_trainable(model, mode):
    for p in model.parameters():
        p.requires_grad = False
    if mode == "all":
        for p in model.parameters():
            p.requires_grad = True
    elif mode == "text":
        for m in (model.text_model, model.text_projection):
            for p in m.parameters():
                p.requires_grad = True
    elif mode == "last_block":
        for m in (model.text_model, model.text_projection, model.visual_projection,
                  model.vision_model.encoder.layers[-1], model.vision_model.post_layernorm):
            for p in m.parameters():
                p.requires_grad = True
    elif mode == "last2_block":
        for m in (model.text_model, model.text_projection, model.visual_projection,
                  model.vision_model.encoder.layers[-2], model.vision_model.encoder.layers[-1],
                  model.vision_model.post_layernorm):
            for p in m.parameters():
                p.requires_grad = True
    elif mode == "vision":
        for m in (model.vision_model, model.visual_projection):
            for p in m.parameters():
                p.requires_grad = True
    else:
        raise ValueError(f"unknown mode {mode}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="models/clip-vit-base-patch32")
    ap.add_argument("--csv", default=DEFAULT_CSV)
    ap.add_argument("--image-root", default=DEFAULT_IMG)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--mode", default="text", choices=["text", "last_block", "last2_block", "vision", "all"])
    ap.add_argument("--loss", default="infonce", choices=["infonce", "sigmoid"])
    ap.add_argument("--sigmoid-bias-init", type=float, default=0.0)
    ap.add_argument("--temp", type=float, default=0.07)
    ap.add_argument("--temp-mode", default="learnable", choices=["fixed", "learnable"])
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="use at most N train images")
    ap.add_argument("--val-limit", type=int, default=0)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cache-dir", default=DEFAULT_CACHE)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--save-every-epoch", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device.type == "cuda":
        print(torch.cuda.get_device_name(0))

    model = CLIPModel.from_pretrained(args.model_dir, use_kernels=False).to(device)
    model.logit_scale.data.fill_(float(torch.log(torch.tensor(1.0 / args.temp))))
    processor = CLIPProcessor.from_pretrained(args.model_dir)

    configure_trainable(model, args.mode)
    temp_params = []
    if args.temp_mode == "learnable":
        model.logit_scale.requires_grad_(True)
        temp_params.append(model.logit_scale)
    else:
        model.logit_scale.requires_grad_(False)

    bias = torch.nn.Parameter(torch.full((), float(args.sigmoid_bias_init)),
                              requires_grad=False).to(device)
    if args.loss == "sigmoid" and args.temp_mode == "learnable":
        bias.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    if bias.requires_grad:
        trainable.append(bias)
    print("trainable params:", sum(p.numel() for p in trainable))

    train_df = load_split(args.csv, "train")
    if args.limit:
        train_df = train_df.head(args.limit).reset_index(drop=True)
    val_df = load_split(args.csv, "val")
    if args.val_limit:
        val_df = val_df.head(args.val_limit).reset_index(drop=True)
    print("train images:", len(train_df), "val images:", len(val_df))

    use_cache = (not args.no_cache) and os.path.exists(
        os.path.join(args.cache_dir, "train_meta.json"))
    train_cache = None
    if use_cache:
        train_cache = ImageCache(args.cache_dir, "train")
        if args.limit:
            if train_cache.filenames[:len(train_df)] != train_df["filename"].tolist():
                raise ValueError("train cache order mismatch")
        elif train_cache.filenames != train_df["filename"].tolist():
            raise ValueError("train cache order mismatch")
        dataset = CachedCaptionDataset(train_df)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=0, pin_memory=False,
            collate_fn=CachedCollator(train_cache, processor), drop_last=True,
        )
    else:
        dataset = CaptionDataset(train_df, args.image_root)
        loader = DataLoader(
            dataset, batch_size=args.batch_size, shuffle=True,
            num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
            collate_fn=ClipCollator(processor), drop_last=True,
        )
    print("use_cache:", use_cache)

    steps_per_epoch = max(1, len(loader) // args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(0.05 * total_steps), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    log_path = os.path.join(args.output_dir, "train_log.csv")
    log_f = open(log_path, "w", newline="", encoding="utf-8")
    log_w = csv.writer(log_f)
    log_w.writerow(["epoch", "step", "loss", "lr", "elapsed_sec"])

    metrics_history = []
    best_score = -1.0
    global_step = 0
    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_start = time.time()
        running = 0.0
        n_logged = 0
        optimizer.zero_grad(set_to_none=True)
        for step, inputs in enumerate(loader, start=1):
            input_ids = inputs["input_ids"].to(device)
            attention_mask = inputs["attention_mask"].to(device)
            pixel_values = inputs["pixel_values"].to(device)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                vision_out = model.vision_model(pixel_values=pixel_values)
                img_emb = F.normalize(model.visual_projection(vision_out.pooler_output), p=2, dim=-1)
                text_out = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
                txt_emb = F.normalize(model.text_projection(text_out.pooler_output), p=2, dim=-1)
                scale = model.logit_scale.exp().clamp(max=100.0)
                logits = scale * (img_emb @ txt_emb.T)
                if args.loss == "infonce":
                    labels = torch.arange(logits.size(0), device=device)
                    loss = 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels))
                else:
                    logits = logits + bias
                    labels = 2 * torch.eye(logits.size(0), device=device) - 1
                    loss = -F.logsigmoid(labels * logits).mean()
            scaler.scale(loss / args.grad_accum).backward()
            running += loss.item()
            n_logged += 1
            if step % args.grad_accum == 0:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1
            if step % 50 == 0 or step == len(loader):
                lr = optimizer.param_groups[0]["lr"]
                print(f"epoch {epoch} step {step}/{len(loader)} loss {running / max(1, n_logged):.4f} "
                      f"lr {lr:.2e} elapsed {time.time() - epoch_start:.0f}s", flush=True)
                log_w.writerow([epoch, step, round(running / max(1, n_logged), 5), lr,
                                round(time.time() - t0, 1)])
                log_f.flush()
                running = 0.0
                n_logged = 0

        eval_bs = min(128, max(16, args.batch_size))
        val_cache_path = os.path.join(args.cache_dir, "val_meta.json")
        if use_cache and not args.val_limit and os.path.exists(val_cache_path):
            val_cache = ImageCache(args.cache_dir, "val")
            val_metrics, *_ = evaluate_split_cached(model, processor, val_df, val_cache, device,
                                                    batch_size=eval_bs)
        else:
            val_metrics, *_ = evaluate_split(model, processor, val_df, args.image_root, device,
                                             batch_size=eval_bs)
        val_metrics = {f"val_{k}": v for k, v in val_metrics.items()}
        val_metrics["epoch"] = epoch
        print("VAL", json.dumps(val_metrics, ensure_ascii=False), flush=True)
        metrics_history.append(val_metrics)
        score = val_metrics["val_avg_R@1"]
        if score > best_score:
            best_score = score
            best_dir = os.path.join(args.output_dir, "best")
            model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            with open(os.path.join(args.output_dir, "best_metrics.json"), "w", encoding="utf-8") as f:
                json.dump({"best_val": val_metrics, "config": vars(args)}, f, ensure_ascii=False, indent=2)
            print("saved best checkpoint, score", best_score, flush=True)
        if args.save_every_epoch:
            epoch_dir = os.path.join(args.output_dir, f"epoch{epoch}")
            model.save_pretrained(epoch_dir)
            processor.save_pretrained(epoch_dir)

    with open(os.path.join(args.output_dir, "history.json"), "w", encoding="utf-8") as f:
        json.dump({"history": metrics_history, "config": vars(args), "elapsed_sec": time.time() - t0},
                  f, ensure_ascii=False, indent=2)
    log_f.close()

    # Evaluate the best checkpoint on the test split.
    best_dir = os.path.join(args.output_dir, "best")
    if os.path.isdir(best_dir):
        best_model = CLIPModel.from_pretrained(best_dir, use_kernels=False).to(device).eval()
        test_df = load_split(args.csv, "test")
        test_cache_path = os.path.join(args.cache_dir, "test_meta.json")
        if use_cache and os.path.exists(test_cache_path):
            test_cache = ImageCache(args.cache_dir, "test")
            test_metrics, *_ = evaluate_split_cached(best_model, processor, test_df, test_cache, device,
                                                     batch_size=min(128, max(16, args.batch_size)))
        else:
            test_metrics, *_ = evaluate_split(best_model, processor, test_df, args.image_root, device,
                                              batch_size=min(128, max(16, args.batch_size)))
        test_metrics["split"] = "test"
        test_metrics["n_images"] = len(test_df)
        with open(os.path.join(args.output_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
            json.dump(test_metrics, f, ensure_ascii=False, indent=2)
        print("TEST", json.dumps(test_metrics, ensure_ascii=False), flush=True)
    print("done, total elapsed", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
