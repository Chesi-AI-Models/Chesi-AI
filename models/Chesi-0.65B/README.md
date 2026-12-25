---
license: apache-2.0
language:
  - zh
tags:
  - chesi
  - base-model
  - pretrained
  - from-scratch
  - chinese
pipeline_tag: text-generation
library_name: chesi065b
---

# Chesi-0.65B-Base（澈思 0.65B 基座）

**一个从零预训练的中文 decoder-only 基座模型**：32 层 / d=1536 / GQA-4 / 词表 48,000 / 上下文 4096，
唯一参数 **678,218,752**（"0.65B" 是代号，不是精确参数量）。
在 1 张昇腾 910B（64 GB）上用 OpenI / SCNet 跑了 **190,833 步 / 200 小时**，语料为 SkyPile-150B 中文子集。

- 许可：Apache-2.0
- 作者：Chesi AI（GitHub 账号 [`Chesi-AI-Models`](https://github.com/Chesi-AI-Models)）
- 日期：2026-12-25
- 权重：`chesi-0.65b-base-bf16.safetensors`（推荐）与 `chesi-0.65b-base-fp32.safetensors`
- 结构代码：随附于本仓库的 [`chesi065b.py`](chesi065b.py)（单文件，只依赖 PyTorch，无本地依赖）

> **请先读「局限」一节。** 这是一个**纯基座（base）模型**，没有做任何指令微调 / 对齐，
> **不会聊天、不会听指令**；而且**没有任何留出评测集与 benchmark 分数**。下面所有数字都是训练期打点，口径已在表中写明。

**权重下载**

- Hugging Face：<https://huggingface.co/GanLin-AI-Models/Chesi-0.65B-Base>（bf16 + fp32）
- GitHub Release `chesi-0.65b-base-20261225`：<https://github.com/Chesi-AI-Models/Chesi-AI/releases/tag/chesi-0.65b-base-20261225>（bf16）

---

## 1. 架构

| 项 | 值 |
|---|---|
| 模型类 | `Chesi065B`（`chesi065b.py`），decoder-only Transformer |
| 唯一参数（tied 去重） | **678,218,752** |
| 层数 `n_layer` | 32 |
| 隐藏维 `d_model` | 1536 |
| 注意力 | 12 头 / 4 KV 头（**GQA-4**，`d_head` = 128，`n_kv_head` = 4） |
| 注意力计算 | `F.scaled_dot_product_attention(is_causal=True)`，KV 头按 step `repeat_interleave` 展开 |
| 线性层 bias | 有（`wq/wk/wv/wo/fc1/fc2` 均带 bias） |
| FFN | `d → 4096 → d`，**2 个矩阵 + GELU** |
| 词表 `vocab_size` | 48,000 |
| 输出头 | 与输入词嵌入 **tied**（`head.weight` 与 `tok.weight` 共享同一份权重，权重文件中 **只存一份**） |
| 位置编码 | RoPE，θ = 10000，`rotary_dim` = 128（全 rotary），`half_split` 旋转，相位表 fp32 |
| 归一化 | **pre-LN**，`LayerNorm`（带 bias） |
| 最大上下文 | **4096**（代码硬断言：序列长度 > 4096 直接抛 `AssertionError`，不支持外推） |
| dropout | 0 |
| 权重格式 | safetensors（`bf16` 与 `fp32` 各一份） |

> 词表是 token id 空间 `[0, 48000)`。**本次发布不包含 tokenizer / 词表文件**，
> 权重以 token id 张量为输入；要用于真实文本，需自行接入与训练语料打包时一致的分词器。

## 2. 训练

| 项 | 值 |
|---|---|
| 语料 | SkyPile-150B 中文子集，packed uint16，24 片，**12,506,448,632 token** |
| 采样方式 | **有放回采样**：190,833 步只覆盖了 63.2% 的唯一窗口（见「局限」） |
| 训练步数 | **190,833 步**（`stop_reason = step_limit`，即跑到设定步数上限停机） |
| 每步 token | batch 16 × seq 4096 = 65,536 → 合计输入 **12,506,431,488 token**（约 12.5B） |
| 数值精度 | bf16 autocast + fp32 主权重 |
| 优化器 | `torch.optim.AdamW`（fp32 状态，**未使用** 8-bit 优化器） |
| 学习率 | 6e-4，warmup 200 步后 cosine |
| 训练技巧 | 梯度检查点；交叉熵分块 `chunk=1024` |
| 随机种子 | 1234 |
| 硬件 | 1 × 昇腾 910B（64 GB） |
| 平台 / 任务 | OpenI / SCNet NPU，任务 `chesi_065b_910b_full`（ID 313332143） |
| 墙钟耗时 | **200:01:50**（11,999.93 分钟） |
| 峰值显存 | 37.94 GiB |
| 发布权重 | 从 `ckpt/last.pt` 剥离优化器后导出（bf16 / fp32 各一份） |

### Loss（训练期打点，train-loss 口径）

| 口径 | 值 |
|---|---|
| 最后一条打点（step 190,830，10 步均值） | **2.8883** |
| step > 190,000 的 83 个打点均值 | **2.9185**（对应 ppl ≈ 18.5） |
| `losses_tail` 末 20 条均值 | 2.907 |

> 口径说明：以上均为**训练语料上的打点**，语料是**有放回采样**的，**不是** held-out 评测。
> 它们能说明「训练确实在收敛、末段大体平稳」，**不能**当作泛化能力或任何 benchmark 分数。

### 发布前验收（本机 CPU 实跑，sanity check）

| 检查项 | 结果 |
|---|---|
| `ckpt/last.pt` 用 `Chesi065B` `strict=True` 加载 | 成功 |
| 参数量 | 678,218,752，与 `train_result.json` 一致 |
| 优化器状态步数 | 190,833 |
| 真实语料 8 个 4096 窗口、fp32 前向 loss | 均值 **3.0687**（标准差 0.27） |

> 第 4 项只是**加载自检**（确认导出的权重能跑、量级与训练末段一致），**不是评测**。

## 3. 怎么用

依赖只有 `torch` + `safetensors`。`chesi065b.py` 是独立单文件模型定义（不需要训练框架）。

```bash
pip install torch safetensors
python load_example.py --weights chesi-0.65b-base-bf16.safetensors
```

最小代码（完整可运行版本见 [`load_example.py`](load_example.py)）：

```python
import torch
from safetensors.torch import load_file
from chesi065b import Chesi065B

model = Chesi065B()                                  # 随机初始化，只为拿到结构
sd = load_file("chesi-0.65b-base-bf16.safetensors")
missing, unexpected = model.load_state_dict(sd, strict=False)
assert list(missing) == ["head.weight"] and not unexpected   # 唯一缺的键就是 tied 的输出头
model.head.weight = model.tok.weight                 # 手动 tie 回来（必须）
model.eval()
# 若要用 bf16 跑：model = model.to(torch.bfloat16)

ids    = torch.randint(0, 48000, (1, 64))            # token id ∈ [0, 48000)
target = torch.randint(0, 48000, (1, 64))
with torch.no_grad():
    logits, loss = model(ids, targets=target, chunk=1024, use_ckpt=False, return_logits=True)
    # 或只算 loss：_, loss = model(ids, targets=target, chunk=1024, use_ckpt=False)
print(logits.shape, float(loss))
```

要点：

- **缺 `head.weight` 是正常的**：tied embedding 只存了一份，`load_state_dict(strict=False)` 后必须补
  `model.head.weight = model.tok.weight`，否则输出头是随机初始化的。
- `forward(idx)` 只做前向时要么传 `targets=` 算 loss，要么 `return_logits=True` 拿 logits；不带 `targets` 且不取 logits 会抛错。
- 序列长度硬上限 **4096**，超了直接报错（设计如此，不静默截断）。
- 推理时传 `use_ckpt=False`；`chunk` 是 CE 分块大小（默认 1024）。
- `sdpa_kernel` 在 CPU / 昇腾上可能不可用，代码会自动回退到默认 SDPA 后端（不静默改变权重行为）；
  可用环境变量 `CHESI_ATTN_BACKEND=plain` 显式关闭后端固定。

## 4. 局限（必读）

1. **没有留出评测集，不存在任何 benchmark 分数。** 没有验证 loss、没有 MMLU / C-Eval / CMMLU / 困惑度榜单数字。
   任何把本模型与其它模型比"能力"的数字都不在本卡片的声明范围内。
2. **它是纯基座模型。** 未做 SFT、RLHF、DPO、指令微调或任何对齐；**不会聊天、不遵循指令、不做安全拒答**，
   给它提问只会得到续写式的文本。
3. **上下文硬上限 4096 token**，无 RoPE scaling，不能外推。
4. **训练语料有放回采样**：190,833 步只覆盖了 63.2% 的唯一窗口；表中 loss 是训练口径，不是泛化指标。
5. **规模有限**：0.65B 参数，能力上限低；可能复读、跑题、出现事实错误与幻觉，也可能生成不安全/有偏见内容。
6. **未发布 tokenizer / 词表 / 训练框架 / 评测脚本**；本次只发结构代码与两份权重。
7. 只在中文语料上训练过，其它语言只是 token 空间上的偶然覆盖。
8. 没有做量化、没有做长上下文或推理加速适配；也没有做任何安全红队评估。

## 5. 文件与校验

| 文件 | 大小（字节） | SHA-256 |
|---|---:|---|
| `chesi-0.65b-base-bf16.safetensors` | 1,356,484,984 | `18d0ab92f5377eca8b357c2cc22711113a72346c3ed04d8901f730ce8eb48786` |
| `chesi-0.65b-base-fp32.safetensors` | 2,712,922,432 | `40f8ff80e875029b8c3df47ed0b4ef99ee9d8bf802777cf7ea3b154ac3ccdb5d` |
| `config.json` | — | 见 `SHA256SUMS.txt` |
| `chesi065b.py` | — | 见 `SHA256SUMS.txt` |
| `load_example.py` | — | 见 `SHA256SUMS.txt` |
| `train_result.json` | — | 见 `SHA256SUMS.txt` |

- `bf16`：1.26 GiB，日常推理 / 微调用它；`fp32`：2.53 GiB，精确复现 / 继续训练用。
- 全量清单见 [`SHA256SUMS.txt`](SHA256SUMS.txt)（`sha256sum -c SHA256SUMS.txt` 可直接校验）。
- 校验权重字节数即可判断下载是否完整：bf16 = **1,356,484,984** 字节，fp32 = **2,712,922,432** 字节。

## 6. 许可

Apache License 2.0，全文见 [`LICENSE`](LICENSE)。

## 7. 引用

```bibtex
@misc{chesi065b_base_2026,
  author       = {Chesi AI},
  title        = {Chesi-0.65B-Base: a from-scratch Chinese decoder-only base model (678,218,752 parameters)},
  year         = {2026},
  month        = dec,
  publisher    = {Chesi AI},
  note         = {Apache-2.0. Base model only; no SFT/RLHF; no held-out evaluation set.},
  howpublished = {\url{https://github.com/Chesi-AI-Models/Chesi-AI}}
}
```

---

## English summary (one paragraph)

**Chesi-0.65B-Base** is a from-scratch Chinese decoder-only Transformer base model
(32 layers, d=1536, 12 heads with 4 KV heads / GQA-4, d_head=128, FFN 4096 with GELU,
vocab 48,000 with tied embeddings, pre-LN LayerNorm, RoPE θ=1e4 full rotary, hard
max sequence length 4096). It has **678,218,752 unique parameters** ("0.65B" is a code name).
Trained for 190,833 steps (batch 16 × seq 4096 ≈ 12.5B input tokens) on a SkyPile-150B Chinese subset
packed as uint16 (24 shards, 12,506,448,632 tokens, sampled **with replacement**, covering 63.2% of unique windows),
on **one Ascend 910B (64 GB)** via OpenI/SCNet in 200 h 02 min, bf16 autocast with fp32 master weights and fp32 AdamW,
lr 6e-4 (200-step warmup, cosine). Last logged training loss 2.8883 (step 190,830, 10-step mean); mean of the 83 logs after step 190,000 is 2.9185.

**Limitations, plainly:** it is a *base* model — no SFT, no RLHF, no instruction following, no chat safety behaviour;
**there is no held-out evaluation set and no benchmark score of any kind**; the context limit is hard 4096;
all reported losses are training-side numbers on with-replacement-sampled data; 0.65B capacity is small and the model
can repeat, hallucinate or produce unsafe text; no tokenizer is shipped with this release.
License: Apache-2.0. Author: Chesi AI (GitHub `Chesi-AI-Models`), 2026-12-25.
