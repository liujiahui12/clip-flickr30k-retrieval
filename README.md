# CLIP 图文匹配实验（Flickr30k）

基于 CLIP ViT-B/32 的图文匹配 / 跨模态检索实验仓库：包含零样本基线、对比学习微调、视觉编码器适应（改进实验）、损失与温度消融、批大小对照、多种子稳定性验证和定量错误分析。

模型权重、数据集、图像缓存和训练 checkpoint 不随仓库分发，下载与放置方式见 [data/README.md](data/README.md)。以下命令均假设在**仓库根目录**执行。

## 实验结果

Flickr30k 测试集（1000 张图像 / 5000 条描述），指标为 R@1（%）。`平均 R@1` 是 I→T 与 T→I 两个方向 R@1 的均值。下表将基线、文本端对照、改进实验和批大小试验放在同一评测口径下汇总。

| 编号 | 训练范围 | 损失 / 温度 | I→T R@1 | T→I R@1 | 平均 R@1 | 说明 |
|:--|:--|:--|--:|--:|--:|:--|
| — | 零样本（不训练） | — | 79.3 | 58.8 | 69.0 | 基线 |
| E1 | 文本编码器 | InfoNCE，τ 可学习 | 78.4 | 57.0 | 67.7 | 文本端对照 |
| E2 | 文本编码器（lr=1e-6） | InfoNCE，τ 可学习 | 78.3 | 59.3 | 68.8 | 文本端对照 |
| E3 | 文本编码器 | Sigmoid，bias=0 | 65.7 | 46.7 | 56.2 | 损失对照 |
| E3b | 文本编码器（bias=-10） | Sigmoid，τ、b可学习 | 76.3 | 55.7 | 66.0 | 损失对照 |
| E4 | 文本编码器 | InfoNCE，τ=0.07 固定 | 78.4 | 56.9 | 67.7 | 温度对照 |
| E5 | 末 1 视觉块 + 文本，2 epoch | InfoNCE，τ 可学习 | 81.1 | 68.2 | 74.6 | **改进** |
| E6 | 末 1 视觉块 + 文本，4 epoch | InfoNCE，τ 可学习 | 82.4 | 69.5 | 75.9 | **改进** |
| E7 | 末 2 视觉块 + 文本，2 epoch | InfoNCE，τ 可学习 | 83.2 | 69.0 | 76.1 | **改进** |
| E8a | 末 1 视觉块 + 文本，batch 128，2 epoch | InfoNCE，τ 可学习 | 81.4 | 67.3 | 74.4 | 批大小对照 |
| E8b | 末 1 视觉块 + 文本，batch 128，4 epoch | InfoNCE，τ 可学习 | 82.5 | 68.7 | 75.6 | 批大小对照 |

结果分析：

- 零样本 CLIP 已经很强（平均 R@1 69.0%）；只微调文本端没有稳定提升。
- **改进实验（E5–E7）：** 解冻视觉编码器最后一个 Transformer 块带来最大收益：平均 R@1 从 69.0% 升到 74.6%（2 epoch）/ 75.9%（4 epoch）；解冻最后两个块为 76.1%。
- 固定温度与可学习温度（E1 vs E4）几乎无差异；温度只改变 softmax 的尖锐程度，检索排序使用余弦相似度。
- Sigmoid 损失对偏置初始化很敏感：E3（bias=0）测试平均 R@1 为 56.2%，把 bias 初始化为 −10（E3b）后为 66.0%，但仍低于零样本与 InfoNCE。
- 把 batch 从 64 增到 128（E8a/E8b）没有超过同 epoch 的 E5/E6，说明在该数据规模下单纯增加批内负样本数量不够。
- 多种子重复（种子 42/43/44）下，E1/E5/E7 的平均 R@1 分别为 67.74%±0.16、74.40%±0.27、76.04%±0.05（均值±总体标准差）。
- 对 E6 的 176 个 I→T top-1 错误做统计：72.2% 的误检描述来自查询图视觉上最相似的 10 张图（排除自身），30.7% 与至少一条真值描述的词级 Jaccard 相似度 ≥ 0.3（93.8% ≥ 0.1）；错误主要来自语义相近的难负样本。
- 统计参考：按二项分布近似，测试集 I→T R@1（n=1000）的 95% 置信区间约为 ±2.4 个百分点，T→I R@1（n=5000）约为 ±1.3 个百分点，因此 0.2 个百分点级别的差异不应视为显著。

## 环境

- Python 3.12
- PyTorch 2.6.0+cu124、torchvision 0.21.0+cu124
- Transformers 5.27.1
- 测试环境：Windows 11、Intel i7-14650HX、16 GB 内存、NVIDIA GeForce RTX 4060 Laptop 8 GB

建议先单独安装 PyTorch（CUDA 12.4 版本），再安装其余依赖：

```bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

脚本内部设置了 `USE_HUB_KERNELS=NO`，并在加载 CLIP 时传入 `use_kernels=False`，以避免 Transformers 5.x 在离线/受限网络下尝试加载 hub kernel。

## 数据与模型准备

数据与权重未包含在仓库中。详细说明见 [data/README.md](data/README.md)，放置完成后目录应为：

```text
data/
├─ flickr_annotations_30k.csv
├─ flickr30k-images.zip          # 原始压缩包（可选保留）
├─ flickr30k-images/             # 解压后的 31,783 张 jpg
├─ annotations_clean.json        # prepare_data.py 生成
└─ cache/                        # build_cache.py 生成
models/
└─ clip-vit-base-patch32/        # CLIP 权重、config 和 tokenizer
```

数据准备：

```bash
python code/prepare_data.py
python code/build_cache.py --splits train,val,test   # 可选，但强烈建议
```

`build_cache.py` 把 CLIP 预处理后的图像按 uint8 存成 `data/cache/{train,val,test}_imgs_u8.dat`，训练时直接读取，避免每个 epoch 重复解码 JPEG。有缓存时，在 RTX 4060 Laptop 上 2 epoch 微调约 2.5 分钟；没有缓存时 2 epoch 约 12 分钟/epoch 量级。

## 运行实验

零样本基线：

```bash
python code/eval_clip.py --model-dir models/clip-vit-base-patch32 \
  --split test --cache-dir data/cache --output results/zero_test.json
```

> 注意：使用 `--cache-dir` 时缓存数组长度必须与数据框一致，因此不要同时用 `--limit` 截断；做小规模快速测试时可去掉 `--cache-dir`，或使用完整 split。

E1（只微调文本端）：

```bash
python code/train_clip.py --output-dir results/ft_text_infonce --mode text \
  --loss infonce --temp-mode learnable --epochs 2 --batch-size 64 --lr 1e-5
```

其余实验：

```bash
python code/run_experiments2.py          # E3、E4、E2、E5
python code/run_experiments3.py          # E6、E7
python code/run_improvements_stage1.py   # E3b（fair Sigmoid）
python code/run_stage2.py                # E8a/E8b + E1/E5/E7 的 seed 43、44
```

实验配置：

| 编号 | 输出目录 | mode | loss / temperature | batch | lr | epoch |
|---|---|---|---|---:|---:|---:|
| E1 | `results/ft_text_infonce` | text | InfoNCE / learnable | 64 | 1e-5 | 2 |
| E2 | `results/ft_text_infonce_lr1e6` | text | InfoNCE / learnable | 64 | 1e-6 | 2 |
| E3 | `results/ft_text_sigmoid` | text | Sigmoid / learnable | 64 | 1e-5 | 2 |
| E4 | `results/ft_text_fixedtemp` | text | InfoNCE / fixed 0.07 | 64 | 1e-5 | 2 |
| E5 | `results/ft_lastblock_infonce` | last_block | InfoNCE / learnable | 64 | 1e-5 | 2 |
| E6 | `results/ft_lastblock_infonce_e4` | last_block | InfoNCE / learnable | 64 | 1e-5 | 4 |
| E7 | `results/ft_last2block_infonce` | last2_block | InfoNCE / learnable | 64 | 1e-5 | 2 |
| E3b | `results/ft_text_sigmoid_b10` | text | Sigmoid / learnable，bias=−10 | 64 | 1e-5 | 2 |
| E8a | `results/ft_lastblock_b128` | last_block | InfoNCE / learnable | 128 | 1e-5 | 2 |
| E8b | `results/ft_lastblock_b128_e4` | last_block | InfoNCE / learnable | 128 | 1e-5 | 4 |

通用训练设置：AdamW、weight decay 0、余弦退火 + 5% 预热、混合精度、随机种子 42（E1/E5/E7 额外有 43/44）。每个 epoch 每张训练图随机抽取 1 条描述；batch 64 时每个 epoch 为 453 个 batch（丢最后一个不足批）。每个实验按验证集平均 R@1 选 best checkpoint，测试集只用于最终评估、不参与调参。

`train_clip.py` 支持的主要开关：

- `--mode text | last_block | last2_block | vision | all`：可训练范围（本仓库只运行前三类）。
- `--loss infonce | sigmoid`：对比损失类型。
- `--temp-mode learnable | fixed`：温度是否可学习。
- `--sigmoid-bias-init`：Sigmoid 损失的偏置初值（E3b 用 −10）。

## 结果、汇总与图表

仓库中的 `results/` 是轻量结果文件，不包含模型权重：

```text
results/
├─ summary.json              # 零样本 + E1–E7
├─ extras_summary.json       # E3b、E8a/E8b、多种子、错误分析
├─ error_analysis.json       # 定量错误分析
├─ zero_test.json            # 测试集零样本
├─ zero_val.json             # 验证集零样本
├─ zero_test_cached.json     # 缓存预处理一致性检查
├─ ft_*/                     # 每个实验：best_metrics/history/test_metrics/train_log
└─ seeds/                    # E1/E5/E7 的 seed 43、44（同上四个轻量文件）
```

重新汇总：

```bash
python code/make_summary.py
python code/make_extras_summary.py
```

图表脚本：

```bash
python code/make_bar_chart.py              # figures/bar_r1.png
python code/make_framework_figure.py       # figures/framework.png
python code/plot_history.py --result-dir results/ft_lastblock_infonce_e4 \
  --output figures/training_curve.png
# 以下需要训练好的 E6 checkpoint（仓库未包含）：
python code/make_examples_grid.py          # figures/examples_grid.png
python code/make_figures.py --model-dir results/ft_lastblock_infonce_e4/best \
  --out-dir figures                       # figures/tsne.png、examples.png
python code/analyze_errors.py --model-dir results/ft_lastblock_infonce_e4/best \
  --output results/error_analysis.json
```

`figures/` 中的图片：

- `framework.png`：双塔 + 对称 InfoNCE 框架示意；
- `bar_r1.png`：代表性方法的 I→T / T→I R@1 对比（零样本、E2、E3、E5、E6、E7）；
- `examples_grid.png`：E6（验证集最佳）的 2 个正确 + 2 个错误检索样例（上排正确、下排错误）；
- `training_curve.png`：E6 的训练损失与验证 R@1 曲线；
- `tsne.png`、`examples.png`：E6 嵌入的 t-SNE 可视化与额外检索样例。

> 注：`examples_grid.png` 和 `examples.png` 中的 `[正确]`/`[错误]` 按“检索结果是否命中原始图像”判断；标为 `[错误]` 的样例可能是语义相近、但实际来自另一张测试图的描述。

训练完 E6 后重新运行 `make_examples_grid.py`、`make_figures.py`、`analyze_errors.py` 可以复现这些图和错误统计。检查点不随仓库分发，原因见下。

## 评价指标与实现说明

- **I→T R@K**：对每张查询图在 5000 条候选描述中排序，5 条正确描述中任意一条进入前 K 即命中。
- **T→I R@K**：对每条描述在 1000 张图像中排序，正确图像进入前 K 即命中。
- **mAP**：I→T 在 5 条相关描述上的平均精度；T→I 为正确图像倒数排名的均值。
- **平均 R@1**：`(I→T R@1 + T→I R@1) / 2`，仅用于本仓库汇总。

核心代码：

- `code/common.py`：数据读取、图像/文本编码、R@K/mAP、缓存评测；
- `code/train_clip.py`：微调、验证选模、测试；
- `code/eval_clip.py`：独立评测；
- `code/build_cache.py` / `code/prepare_data.py`：数据准备；
- `code/analyze_errors.py`：定量错误分析。

## 仓库结构

```text
.
├─ README.md
├─ requirements.txt
├─ .gitignore
├─ code/            # 数据准备、训练、评测、汇总、作图和错误分析脚本
├─ results/         # 轻量 JSON/CSV 指标（不含 best/ 权重）
├─ figures/         # 实验图表
└─ data/README.md   # 数据与预训练模型下载说明
```

## 不包含的内容

以下大文件/第三方资源未提交到仓库：

- Flickr30k 图片、标注 CSV、预处理缓存（`data/`）；
- CLIP 预训练权重（`models/clip-vit-base-patch32/`）；
- 每个实验的模型 checkpoint（`results/**/best/`，每个约 577 MB；本实验 16 个 run 约 9 GB）；
- 本地虚拟环境（`.venv/`）与 pip 缓存。

模型 checkpoint 对 GitHub 的 100 MB 单文件限制来说过大，也不适合用 Git LFS 存放全部 run。需要精确复现定性图/错误分析时，按上面的 E6 命令训练即可；如果只查看指标，直接使用本仓库的轻量结果即可。

## 数据与许可

- 数据集：[nlphuji/flickr30k](https://huggingface.co/datasets/nlphuji/flickr30k)（Flickr30k 原始论文：Young et al., TACL 2014；Karpathy 划分：Karpathy & Fei-Fei, CVPR 2015）。
- 预训练模型：[openai/clip-vit-base-patch32](https://huggingface.co/openai/clip-vit-base-patch32)（CLIP：Radford et al., ICML 2021）。
- 本仓库不再分发数据集图片和模型权重，使用时请遵守各自的许可与条款。中国大陆网络下载不便时，可将 `huggingface.co` 替换为 `hf-mirror.com`。
- 本仓库代码用于实验复现与学习交流；如需开源发布，请自行添加 LICENSE。

## 局限

- 只使用单一模型规模（CLIP ViT-B/32）和单一数据集（Flickr30k）；受 8 GB 显存限制，batch 最大只尝试到 128。
- 主表为单一种子 42 的结果；多随机种子验证只覆盖 E1/E5/E7。
- E3b 后 Sigmoid 仍低于 InfoNCE；E8 的更大 batch 没有带来收益，说明该规模下负样本的“质量”可能比数量更关键。
- 结果来自单卡训练，不同硬件/软件版本下可能有小幅数值波动。
