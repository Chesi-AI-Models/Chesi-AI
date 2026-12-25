# -*- coding: utf-8 -*-
"""Chesi-0.65B-Base 最小加载 / 前向示例（只依赖 torch + safetensors）。

用法：
    pip install torch safetensors
    python load_example.py --weights chesi-0.65b-base-bf16.safetensors
    python load_example.py --weights chesi-0.65b-base-fp32.safetensors --dtype float32

说明：
  * 权重文件里的 key 与 chesi065b.Chesi065B 的 state_dict 一一对应，**只缺 `head.weight`**。
    这是正常的：输出头与输入词嵌入 tied，导出时只存了一份（`tok.weight`）。
    所以 load_state_dict(strict=False) 之后必须手动 `model.head.weight = model.tok.weight`，
    否则输出头保持随机初始化。
  * `Chesi065B.forward` 只做前向时要么传 targets 算 loss，要么 return_logits=True 拿 logits。
  * 序列长度硬上限 4096（超了直接 AssertionError）。示例默认用 seq=32 只为 CPU 上跑得快。
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from chesi065b import Chesi065B  # noqa: E402  (随附的独立模型文件)
from safetensors.torch import load_file  # noqa: E402

DEFAULT_WEIGHTS = "chesi-0.65b-base-bf16.safetensors"


def build_model(weights_path, dtype=torch.float32):
    """加载 safetensors -> Chesi065B（已 tie 输出头、eval 模式）。"""
    model = Chesi065B()                       # 结构 + 随机初始化
    sd = load_file(weights_path)              # dict[str, Tensor]
    missing, unexpected = model.load_state_dict(sd, strict=False)
    # 唯一允许缺的键是 tied 的 head.weight；多出来的键一律说明文件不对
    if list(missing) != ["head.weight"] or unexpected:
        raise RuntimeError(f"权重不匹配: missing={list(missing)} unexpected={list(unexpected)}")
    model.head.weight = model.tok.weight      # 手动 tie 回来（关键一步）
    model = model.to(dtype).eval()
    print(f"loaded {weights_path}: {len(sd)} tensors, "
          f"params {model.num_params():,} (unique), dtype={dtype}")
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=os.path.join(HERE, DEFAULT_WEIGHTS),
                    help="safetensors 权重路径（bf16 或 fp32）")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument("--seq", type=int, default=32, help="示例序列长度（硬上限 4096）")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--vocab", type=int, default=48000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[args.dtype]
    model = build_model(args.weights, dtype=dtype)

    # 示例只演示接口：随机 token id（真实使用请换成你自己的 tokenizer 输出的 id，范围 [0, 48000)）
    g = torch.Generator().manual_seed(args.seed)
    ids = torch.randint(0, args.vocab, (args.batch, args.seq), generator=g)
    target = torch.randint(0, args.vocab, (args.batch, args.seq), generator=g)

    with torch.no_grad():
        _, loss = model(ids, targets=target, chunk=1024, use_ckpt=False)
    print(f"forward ok: batch={args.batch} seq={args.seq} loss={float(loss):.4f}")

    with torch.no_grad():
        logits, _ = model(ids, targets=None, chunk=1024, use_ckpt=False, return_logits=True)
    print(f"logits shape: {tuple(logits.shape)} dtype={logits.dtype}")


if __name__ == "__main__":
    main()
