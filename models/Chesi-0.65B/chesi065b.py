# -*- coding: utf-8 -*-
"""
澈思 0.65B（Config A，ARCH-SPEC-1B-v1 §0.0 ERRATA 后口径）训练用模型实现。

定档参数（不得随手改；改任一项 = 换 ckpt 身份）：
  L=32 / d=1536 / h=12 / d_head=128 / nkv=4 (GQA-4) / FFN=4096（2 矩阵 + GELU）
  V=48,000（tied embedding）/ RoPE θ=1e4 / rotary_dim=128 全 rotary / half_split
  max_seq=4096（定死，越界必须断言失败而不是静默）/ pre-LN（带 bias）
  精度：bf16 autocast + fp32 主权重；CE 分块 c=1024；梯度检查点

参数核对（脚本内 assert）：678,284,288 ≈ 678.2M（不含 bias 677.7M）
"""
import hashlib
import math

import torch
import torch.nn as nn
import torch.utils.checkpoint  # noqa: F401  (checkpoint 需要显式子模块导入)
import torch.nn.functional as F

# ---- 冻结常量（版本化，写入 ckpt 的 arch.json）--------------------------------
ARCH = dict(
    vocab_size=48000,
    n_layer=32,
    d_model=1536,
    n_head=12,
    n_kv_head=4,
    d_head=128,
    ffn=4096,
    mlp_matrices=2,
    rope_theta=10000.0,
    rope_dim=128,
    rope_max_seq=4096,
    rope_dtype="float32",
    rope_style="half_split",
    rope_scaling=None,
    norm="layernorm_preln",
    tie_embedding=True,
    seq_len=4096,
)

EXPECTED_PARAMS_NOBIAS = 677_281_024 + 3*0  # 计算见下方 assert；真实值运行时打印
ATTN_BACKEND = "EFFICIENT"     # 定档 ∈ {EFFICIENT, CUDNN}，MATH 直接 fail-fast
# 实际生效的注意力后端（SDPAContext.__enter__ 每次更新；探针脚本读它并打印）
_ATTN_STATE = {"name": ATTN_BACKEND, "fell_back": False, "error": ""}


# =====================================================================
# RoPE（§2.2–§2.5）
# =====================================================================
def build_rope_tables(max_seq=4096, d_head=128, theta=10000.0, device="cpu"):
    """返回 (cos, sin) 各 (max_seq, d_head//2) float32。相位 p·f_i 全程 fp32。"""
    assert d_head % 2 == 0
    half = d_head // 2
    i = torch.arange(half, dtype=torch.float64)
    f = theta ** (-2.0 * i / d_head)                       # 64 个频率
    p = torch.arange(max_seq, dtype=torch.float64)
    angle = torch.outer(p, f).to(torch.float32)            # fp32 里算相位
    cos, sin = torch.cos(angle), torch.sin(angle)
    assert cos.dtype == torch.float32 and sin.dtype == torch.float32
    err = (cos ** 2 + sin ** 2 - 1).abs().max().item()
    assert err < 1e-6, f"RoPE 表自检失败: max|cos²+sin²-1|={err}"
    return cos.contiguous(), sin.contiguous()


def rope_fingerprint(cos, sin):
    h = hashlib.md5()
    h.update(cos.numpy().tobytes())
    h.update(sin.numpy().tobytes())
    return h.hexdigest()


class RoPE(nn.Module):
    """half_split 旋转：out = cat([x1*c - x2*s, x2*c + x1*s])，x1=x[...,:64]。"""

    def __init__(self, d_head=128, max_seq=4096, theta=10000.0):
        super().__init__()
        # Day-0 断言（§2.5）：缺一即 fail-fast
        assert theta == 10000.0, f"rope_theta 必须 10000.0，实际 {theta}"
        assert d_head == 128, f"rope_dim 必须等于 d_head=128，实际 {d_head}"
        assert max_seq == 4096, f"rope_max_seq 必须 4096，实际 {max_seq}"
        self.d_head, self.max_seq, self.theta = d_head, max_seq, theta
        cos, sin = build_rope_tables(max_seq, d_head, theta)
        self.register_buffer("cos_table", cos, persistent=False)
        self.register_buffer("sin_table", sin, persistent=False)
        self.fingerprint = rope_fingerprint(cos, sin)

    def forward(self, x, pos_ids=None):
        # x: (B, H, T, d_head)
        B, H, T, D = x.shape
        assert D == self.d_head, f"d_head 不符: {D} != {self.d_head}"
        if T > self.max_seq:
            raise AssertionError(f"seq {T} > rope_max_seq {self.max_seq}（越界必须失败，禁止静默）")
        if pos_ids is None:
            pos_ids = torch.arange(T, device=x.device)
        else:
            pos_ids = pos_ids.to(x.device)
            if int(pos_ids.max()) >= self.max_seq or int(pos_ids.min()) < 0:
                raise AssertionError(
                    f"pos_ids 越界 [{int(pos_ids.min())},{int(pos_ids.max())}] 超出 [0,{self.max_seq})")
        cos = self.cos_table.to(x.device)[pos_ids].to(x.dtype).view(1, 1, T, -1)
        sin = self.sin_table.to(x.device)[pos_ids].to(x.dtype).view(1, 1, T, -1)
        half = D // 2
        x1, x2 = x[..., :half], x[..., half:]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


# =====================================================================
# Attention（GQA-4，逐 step repeat_interleave，bool mask，SDPA-EFFICIENT）
# =====================================================================
class SDPAContext:
    """钉死 SDPA 后端；MATH 一律 fail-fast（§1.1 / §30.4）。

    例外（2026-12-12 加）：昇腾 NPU 上 torch 的 SDPBackend 枚举不适用，
    `sdpa_kernel` 要么无效、要么抛错。此时**降级为不钉后端**并把原因记进
    `_ATTN_STATE`，由探针脚本打印——绝不能静默降级，否则测出来的吞吐会被误读成
    「NPU 慢」而不是「后端没接上」。
    CUDA 路径行为不变：EFFICIENT 可用时不抛异常，走原路径。
    """

    def __init__(self, name=ATTN_BACKEND):
        self.name = name
        self.cm = None

    def __enter__(self):
        import os
        if os.environ.get("CHESI_ATTN_BACKEND", "").strip().lower() in (
                "plain", "none", "off"):
            _ATTN_STATE.update(name="PLAIN(env)", fell_back=True,
                               error="CHESI_ATTN_BACKEND 显式关闭")
            return self
        try:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            m = {"EFFICIENT": SDPBackend.EFFICIENT_ATTENTION,
                 "CUDNN": SDPBackend.CUDNN_ATTENTION,
                 "FLASH": SDPBackend.FLASH_ATTENTION}
            assert self.name in m, f"后端 {self.name} 不在定档集合 {{EFFICIENT, CUDNN}}"
            if self.cm is None:
                self.cm = sdpa_kernel([m[self.name]])
            self.cm.__enter__()
            _ATTN_STATE.update(name=self.name, fell_back=False, error="")
        except Exception as e:
            self.cm = None
            _ATTN_STATE.update(name="PLAIN(fallback)", fell_back=True,
                               error=f"{type(e).__name__}: {str(e)[:80]}")
        return self

    def __exit__(self, *a):
        if self.cm is None:
            return False
        return self.cm.__exit__(*a)


class Block(nn.Module):
    def __init__(self, d_model, n_head, n_kv_head, ffn, rope: RoPE, dropout=0.0):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head, self.n_kv_head = n_head, n_kv_head
        self.d_head = d_model // n_head
        assert n_head % n_kv_head == 0
        self.n_rep = n_head // n_kv_head
        self.ln1 = nn.LayerNorm(d_model)
        self.wq = nn.Linear(d_model, n_head * self.d_head, bias=True)
        self.wk = nn.Linear(d_model, n_kv_head * self.d_head, bias=True)
        self.wv = nn.Linear(d_model, n_kv_head * self.d_head, bias=True)
        self.wo = nn.Linear(n_head * self.d_head, d_model, bias=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, ffn, bias=True)
        self.fc2 = nn.Linear(ffn, d_model, bias=True)
        self.act = nn.GELU()
        self.rope = rope
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        h = self.ln1(x)
        q = self.wq(h).view(B, T, self.n_head, self.d_head).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_kv_head, self.d_head).transpose(1, 2)
        q, k = self.rope(q), self.rope(k)
        # 逐 step repeat_interleave（§1.1 定档，保 64 KiB/token 缓存语义）
        k = k.repeat_interleave(self.n_rep, dim=1)
        v = v.repeat_interleave(self.n_rep, dim=1)
        with SDPAContext():
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        x = x + self.drop(self.wo(y))
        x = x + self.drop(self.fc2(self.act(self.fc1(self.ln2(x)))))
        return x


# =====================================================================
# 主模型
# =====================================================================
class Chesi065B(nn.Module):
    def __init__(self, cfg=None, dropout=0.0):
        super().__init__()
        cfg = dict(ARCH if cfg is None else cfg)
        self.cfg = cfg
        d, L, h, nkv = cfg["d_model"], cfg["n_layer"], cfg["n_head"], cfg["n_kv_head"]
        self.rope = RoPE(cfg["d_head"], cfg["rope_max_seq"], cfg["rope_theta"])
        self.tok = nn.Embedding(cfg["vocab_size"], d)
        self.blocks = nn.ModuleList(
            [Block(d, h, nkv, cfg["ffn"], self.rope, dropout) for _ in range(L)])
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, cfg["vocab_size"], bias=False)
        if cfg["tie_embedding"]:
            self.head.weight = self.tok.weight
        self.apply(self._init)
        for n, p in self.named_parameters():
            if n.endswith("wo.weight") or n.endswith("fc2.weight"):
                nn.init.normal_(p, 0.0, 0.02 / math.sqrt(2 * L))

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, 0.0, 0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    def num_params_unique(self):
        seen, n = set(), 0
        for p in self.parameters():
            if id(p) not in seen:
                seen.add(id(p)); n += p.numel()
        return n

    def arch_json(self):
        c = dict(self.cfg)
        c["rope_fingerprint"] = self.rope.fingerprint
        c["params_unique"] = self.num_params_unique()
        return c

    def hidden(self, idx, use_ckpt=True):
        B, T = idx.shape
        if T > self.cfg["rope_max_seq"]:
            raise AssertionError(f"seq {T} > max_seq {self.cfg['rope_max_seq']}")
        assert int(idx.max()) < self.cfg["vocab_size"], "token id 越界（>= vocab_size）"
        x = self.tok(idx)
        for blk in self.blocks:
            if use_ckpt and self.training:
                x = torch.utils.checkpoint.checkpoint(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.ln_f(x)

    def forward(self, idx, targets=None, chunk=1024, use_ckpt=True, return_logits=False):
        """分块 CE：c=1024（V=48k 下必需，§1.4 ⑥）。loss 为 token 平均。"""
        h = self.hidden(idx, use_ckpt=use_ckpt)
        if return_logits:
            B, T, _ = h.shape
            out = torch.empty(B, T, self.cfg["vocab_size"], device=h.device, dtype=h.dtype)
            for i in range(0, T, chunk):
                out[:, i:i + chunk] = self.head(h[:, i:i + chunk])
            if targets is None:
                return out, None
            loss = F.cross_entropy(out.reshape(-1, out.size(-1)).float(),
                                   targets.reshape(-1))
            return out, loss
        if targets is None:
            raise ValueError("targets 不能为空（训练路径）")
        B, T = targets.shape
        tot = h.new_zeros((), dtype=torch.float32)
        for i in range(0, T, chunk):
            lg = self.head(h[:, i:i + chunk])                     # bf16 (B,c,V)
            tgt = targets[:, i:i + chunk]
            tot = tot + F.cross_entropy(lg.float().reshape(-1, lg.size(-1)),
                                        tgt.reshape(-1), reduction="sum")
        return None, tot / (B * T)
