import json
import os

ROOT = "."
RESULTS = os.path.join(ROOT, "results")

METHODS = [
    ("zero_shot", "Zero-shot CLIP", os.path.join(RESULTS, "zero_test.json")),
    ("text_infonce_lr1e5", "Text-only InfoNCE (lr=1e-5)",
     os.path.join(RESULTS, "ft_text_infonce", "test_metrics.json")),
    ("text_infonce_lr1e6", "Text-only InfoNCE (lr=1e-6)",
     os.path.join(RESULTS, "ft_text_infonce_lr1e6", "test_metrics.json")),
    ("text_sigmoid", "Text-only Sigmoid",
     os.path.join(RESULTS, "ft_text_sigmoid", "test_metrics.json")),
    ("text_fixedtemp", "Text-only Fixed-temp",
     os.path.join(RESULTS, "ft_text_fixedtemp", "test_metrics.json")),
    ("lastblock_infonce", "LastBlock InfoNCE (2 ep)",
     os.path.join(RESULTS, "ft_lastblock_infonce", "test_metrics.json")),
    ("lastblock_infonce_e4", "LastBlock InfoNCE (4 ep)",
     os.path.join(RESULTS, "ft_lastblock_infonce_e4", "test_metrics.json")),
    ("last2block_infonce", "Last2Block InfoNCE (2 ep)",
     os.path.join(RESULTS, "ft_last2block_infonce", "test_metrics.json")),
]


def load_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    out = []
    for key, name, path in METHODS:
        if not os.path.exists(path):
            continue
        item = {"key": key, "name": name, "metrics": load_json(path)}
        d = os.path.dirname(path)
        hist = os.path.join(d, "history.json")
        if os.path.exists(hist):
            h = load_json(hist)
            item["elapsed_sec"] = h.get("elapsed_sec")
            item["config"] = h.get("config")
            item["history"] = h.get("history")
        out.append(item)
    with open(os.path.join(RESULTS, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print("methods:", [o["name"] for o in out])


if __name__ == "__main__":
    main()
