import os
import subprocess
import sys

py = sys.executable
code = "code"
res = "results"
env = os.environ.copy()
env["USE_HUB_KERNELS"] = "NO"

jobs = [
    ("ft_text_sigmoid", ["--mode", "text", "--loss", "sigmoid", "--temp-mode", "learnable", "--epochs", "2", "--lr", "1e-5"]),
    ("ft_text_fixedtemp", ["--mode", "text", "--loss", "infonce", "--temp-mode", "fixed", "--epochs", "2", "--lr", "1e-5"]),
    ("ft_text_infonce_lr1e6", ["--mode", "text", "--loss", "infonce", "--temp-mode", "learnable", "--epochs", "2", "--lr", "1e-6"]),
    ("ft_lastblock_infonce", ["--mode", "last_block", "--loss", "infonce", "--temp-mode", "learnable", "--epochs", "2", "--lr", "1e-5"]),
]

for name, args in jobs:
    print("=== " + name + " ===", flush=True)
    cmd = [py, os.path.join(code, "train_clip.py"), "--output-dir", os.path.join(res, name),
           "--batch-size", "64"] + args
    r = subprocess.run(cmd, env=env)
    print("exit code:", r.returncode, flush=True)
print("ALL DONE")
