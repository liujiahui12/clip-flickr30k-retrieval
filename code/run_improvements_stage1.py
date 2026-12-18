import os
import subprocess
import sys

py = sys.executable
code = "code"
res = "results"
env = os.environ.copy()
env["USE_HUB_KERNELS"] = "NO"

jobs = [
    ("fair_sigmoid_bias-10", [
        "--output-dir", os.path.join(res, "ft_text_sigmoid_b10"),
        "--mode", "text", "--loss", "sigmoid", "--temp-mode", "learnable",
        "--epochs", "2", "--batch-size", "64", "--lr", "1e-5", "--sigmoid-bias-init", "-10"]),
]

for name, args in jobs:
    print("=== " + name + " ===", flush=True)
    r = subprocess.run([py, os.path.join(code, "train_clip.py")] + args, env=env)
    print("exit code:", r.returncode, flush=True)
print("ALL DONE")
