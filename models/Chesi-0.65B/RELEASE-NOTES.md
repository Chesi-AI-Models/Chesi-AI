# Release notes · Chesi-0.65B-Base（2026-12-25）

| 项 | 值 |
|---|---|
| 发布名 | **Chesi-0.65B-Base**（澈思 0.65B 基座） |
| 标签 / 版本 | `chesi-0.65b-base-20261225` |
| 日期 | 2026-12-25 |
| 作者 | Chesi AI（GitHub [`Chesi-AI-Models`](https://github.com/Chesi-AI-Models)） |
| 许可 | Apache-2.0 |
| 唯一参数 | 678,218,752（"0.65B" 为代号） |
| 训练 | 190,833 步 · 约 12.5B 输入 token · 1 × 昇腾 910B（64 GB）· 200:01:50 · OpenI/SCNet 任务 `chesi_065b_910b_full`（ID 313332143） |
| 末段训练 loss | 2.8883（step 190,830，10 步均值）；step>190,000 的 83 个打点均值 2.9185（train-loss 口径，**非** held-out 评测） |
| 定位 | **纯基座（base）模型**：未做 SFT / RLHF / 对齐，不会聊天、不听指令；**无留出评测集、无 benchmark 分数** |

完整模型卡见 [`README.md`](README.md)。

## 本版资产

| 文件 | 字节数 | SHA-256 |
|---|---:|---|
| `chesi-0.65b-base-bf16.safetensors` | 1,356,484,984 | `18d0ab92f5377eca8b357c2cc22711113a72346c3ed04d8901f730ce8eb48786` |
| `chesi-0.65b-base-fp32.safetensors`（仅 HF / OpenI，不上 GitHub Release） | 2,712,922,432 | `40f8ff80e875029b8c3df47ed0b4ef99ee9d8bf802777cf7ea3b154ac3ccdb5d` |
| `config.json` | 1,645 | 见 `SHA256SUMS.txt` |
| `chesi065b.py` | 12,164 | 同上（与训练用 `model.py` 同一份，独立可跑，只依赖 PyTorch） |
| `load_example.py` | 3,519 | 同上（最小加载 + 前向示例，只依赖 torch + safetensors） |
| `train_result.json` | 1,748 | 同上（训练终版结果） |
| `README.md` / `LICENSE` / `RELEASE-NOTES.md` | — | 同上 |

校验：`sha256sum -c SHA256SUMS.txt`（权重文件需与本清单放在同一目录）。

## 分发渠道

| 渠道 | 位置 | 内容 |
|---|---|---|
| GitHub Release | <https://github.com/Chesi-AI-Models/Chesi-AI/releases/tag/chesi-0.65b-base-20261225> | bf16 权重 + 小文件 |
| Hugging Face | <https://huggingface.co/GanLin-AI-Models/Chesi-0.65B-Base> | bf16 + fp32 权重 + 小文件 |
| GitHub 仓库 | [`models/Chesi-0.65B/`](.) | 模型卡 + 结构代码 + 示例（不含权重） |

> 说明：HF 的 token 属于账号 `GanLin-AI-Models`，对组织 `Chesi-AI-Models` 没有写权限（创建组织仓库返回 403），
> 因此 HF 侧发布在 `GanLin-AI-Models/Chesi-0.65B-Base` 命名空间下。

## 本版**不包含**的东西（如实列出）

- **训练器检查点** `ckpt/last.pt`（8.14 GB，含 AdamW 优化器状态）及 `step_*.pt` 中间快照：**不对外发布**，只在作者本机。
- **tokenizer / 词表文件**：未随本版发布；权重以 token id ∈ [0, 48000) 为输入。
- **训练框架 / 数据打包脚本**：未随本版发布。
- **语料**：未随本版发布（SkyPile-150B 原始许可与分发条款由上游决定）。
- **评测结果**：没有留出评测集，因此不存在验证 loss / benchmark 分数。

## 已知边界（与模型卡一致）

1. 纯基座，不能当聊天助手用；输出是续写式文本。
2. 上下文硬上限 4096 token（代码断言，不支持外推）。
3. 训练语料有放回采样，190,833 步仅覆盖 63.2% 唯一窗口；所有 loss 为训练口径。
4. 0.65B 规模能力有限，可能复读、幻觉、输出不安全内容。
5. 发布前只做过加载自检（本机 CPU）：`strict=True` 加载成功、参数数一致、优化器状态步数 190,833、8 个 4096 窗口 fp32 前向 loss 均值 3.0687（sd 0.27）——**是 sanity check，不是评测**。
