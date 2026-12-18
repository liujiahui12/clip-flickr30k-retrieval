import os
import subprocess
import sys

py = sys.executable
code = "code"
res = "results"
env = os.environ.copy()
env["USE_HUB_KERNELS"] = "NO"

jobs = []
# New improvement experiment: larger batch (128) with last visual block,
# both at equal epochs (same data) and equal optimizer steps (4 epochs).
jobs.append(("E8a last_block batch128 2ep",
             ["--output-dir", os.path.join(res, "ft_lastblock_b128"),
              "--mode", "last_block", "--loss", "infonce", "--temp-mode", "learnable",
              "--epochs", "2", "--batch-size", "128", "--lr", "1e-5"]))
jobs.append(("E8b last_block batch128 4ep",
             ["--output-dir", os.path.join(res, "ft_lastblock_b128_e4"),
              "--mode", "last_block", "--loss", "infonce", "--temp-mode", "learnable",
              "--epochs", "4", "--batch-size", "128", "--lr", "1e-5"]))
# Multi-seed repetitions for E1, E5, E7 (seed 42 is the main run).
for seed in (43, 44):
    for name, method in [
        ("e1_text_infonce", ["--mode", "text", "--loss", "infonce", "--temp-mode", "learnable", "--epochs", "2"]),
        ("e5_lastblock_infonce", ["--mode", "last_block", "--loss", "infonce", "--temp-mode", "learnable", "--epochs", "2"]),
        ("e7_last2block_infonce", ["--mode", "last2_block", "--loss", "infonce", "--temp-mode", "learnable", "--epochs", "2"]),
    ]:
        jobs.append((name + " seed " + str(seed),
                     ["--output-dir", os.path.join(res, "seeds", f"{name}_s{seed}"),
                      "--batch-size", "64", "--seed", str(seed), "--lr", "1e-5"] + method))

# Run E8 experiments with batch 128 at the front; multiseed after.
for name, args in jobs:
    print("=== " + name + " ===", flush=True)
    if "--batch-size" not in args:
        args = args + ["--batch-size", "128"]
    r = subprocess.run([py, os.path.join(code, "train_clip.py")] + args, env=env)
    print("exit code:", r.returncode, flush=True)
print("ALL DONE")
