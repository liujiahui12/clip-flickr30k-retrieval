"""Plot training loss and validation R@1 curves from a training result directory."""
import argparse
import csv
import json
import os


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-dir", required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    log_path = os.path.join(args.result_dir, "train_log.csv")
    hist_path = os.path.join(args.result_dir, "history.json")
    epochs_list, loss_list = [], []
    with open(log_path, encoding="utf-8") as f:
        rd = csv.DictReader(f)
        for row in rd:
            epochs_list.append(int(row["step"]))
            loss_list.append(float(row["loss"]))
    with open(hist_path, encoding="utf-8") as f:
        hist = json.load(f)["history"]
    val_avg = [h["val_avg_R@1"] * 100 for h in hist]
    val_i2t = [h["val_i2t_R@1"] * 100 for h in hist]
    val_t2i = [h["val_t2i_R@1"] * 100 for h in hist]

    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), dpi=200)
    # Loss: train_log rows every 50 steps; x-index is not global step, use sequence positions
    ax = axes[0]
    ax.plot(range(1, len(loss_list) + 1), loss_list, marker="o", markersize=2, linewidth=1.2)
    ax.set_xlabel("logging event (one per 50 training steps)")
    ax.set_ylabel("training loss")
    ax.set_title("(a) training loss", fontsize=10)
    ax.grid(alpha=0.3)
    ax = axes[1]
    ep = list(range(1, len(val_avg) + 1))
    ax.plot(ep, val_i2t, marker="o", label="I→T R@1")
    ax.plot(ep, val_t2i, marker="s", label="T→I R@1")
    ax.plot(ep, val_avg, marker="^", label="avg R@1")
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation R@1 (%)")
    ax.set_title("(b) validation R@1", fontsize=10)
    ax.set_xticks(ep)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28),
              ncol=3, frameon=False)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    fig.savefig(args.output, bbox_inches="tight")
    plt.close(fig)
    print("saved", args.output)


if __name__ == "__main__":
    main()
