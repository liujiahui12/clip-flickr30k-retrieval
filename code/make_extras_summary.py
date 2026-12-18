import json
import os
import statistics

ROOT = "."
RES = os.path.join(ROOT, "results")


def load(path):
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def stats_for(seed_metrics):
    vals = [m["avg_R@1"] for m in seed_metrics]
    i2t = [m["i2t_R@1"] for m in seed_metrics]
    t2i = [m["t2i_R@1"] for m in seed_metrics]
    return {
        "n_seeds": len(vals),
        "avg_R@1_mean": statistics.mean(vals),
        "avg_R@1_std": statistics.pstdev(vals) if len(vals) > 1 else 0.0,
        "i2t_R@1_mean": statistics.mean(i2t),
        "i2t_R@1_std": statistics.pstdev(i2t) if len(i2t) > 1 else 0.0,
        "t2i_R@1_mean": statistics.mean(t2i),
        "t2i_R@1_std": statistics.pstdev(t2i) if len(t2i) > 1 else 0.0,
        "runs": [round(v, 4) for v in vals],
    }


def main():
    out = {}
    # multi-seed
    seeds = {}
    key_specs = [
        ("E1", ["ft_text_infonce"],
         ["e1_text_infonce_s43", "e1_text_infonce_s44"]),
        ("E5", ["ft_lastblock_infonce"],
         ["e5_lastblock_infonce_s43", "e5_lastblock_infonce_s44"]),
        ("E7", ["ft_last2block_infonce"],
         ["e7_last2block_infonce_s43", "e7_last2block_infonce_s44"]),
    ]
    for label, main_dirs, seed_dirs in key_specs:
        metrics = []
        for d in main_dirs:
            m = load(os.path.join(RES, d, "test_metrics.json"))
            if m:
                metrics.append(m)
        for d in seed_dirs:
            m = load(os.path.join(RES, "seeds", d, "test_metrics.json"))
            if m:
                metrics.append(m)
        if metrics:
            seeds[label] = stats_for(metrics)
    out["seeds"] = seeds

    # fair sigmoid
    out["sigmoid_bias0"] = load(os.path.join(RES, "ft_text_sigmoid", "test_metrics.json"))
    out["sigmoid_bias_neg10"] = load(os.path.join(RES, "ft_text_sigmoid_b10", "test_metrics.json"))
    # batch size experiments
    out["batch128_2ep"] = load(os.path.join(RES, "ft_lastblock_b128", "test_metrics.json"))
    out["batch128_4ep"] = load(os.path.join(RES, "ft_lastblock_b128_e4", "test_metrics.json"))
    # reference baselines
    out["e5_2ep"] = load(os.path.join(RES, "ft_lastblock_infonce", "test_metrics.json"))
    out["e6_4ep"] = load(os.path.join(RES, "ft_lastblock_infonce_e4", "test_metrics.json"))
    # error analysis
    out["error_analysis"] = load(os.path.join(RES, "error_analysis.json"))

    with open(os.path.join(RES, "extras_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
