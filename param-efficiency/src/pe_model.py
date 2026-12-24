"""Configurable tiny transformer classifier for parameter-efficiency experiments.

Every switch is a candidate idea from the journal: the point is to change *how*
the parameters are spent while keeping the budget, data and schedule fixed.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn


class Attn(nn.Module):
    def __init__(self, d: int, heads: int, qk_norm: bool = False):
        super().__init__()
        assert d % heads == 0
        self.h, self.dk = heads, d // heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.qk_norm = qk_norm
        if qk_norm:
            self.qn = nn.LayerNorm(self.dk)
            self.kn = nn.LayerNorm(self.dk)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.h, self.dk).transpose(1, 2)
        k = k.view(B, T, self.h, self.dk).transpose(1, 2)
        v = v.view(B, T, self.h, self.dk).transpose(1, 2)
        if self.qk_norm:
            q, k = self.qn(q), self.kn(k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.proj(out.transpose(1, 2).reshape(B, T, D))


class MLP(nn.Module):
    """gelu | swiglu (same param count) | lowrank (bottleneck, fewer params)."""

    def __init__(self, d: int, ratio: float = 4.0, kind: str = "gelu"):
        super().__init__()
        hidden = max(8, int(d * ratio))
        self.kind = kind
        if kind == "swiglu":
            hidden = max(8, int(hidden * 2 / 3))       # keep params ≈ equal to gelu
            self.fc = nn.Linear(d, 2 * hidden, bias=False)
            self.proj = nn.Linear(hidden, d, bias=False)
        elif kind == "lowrank":
            rank = max(4, int(hidden / 4))
            self.fc = nn.Linear(d, rank, bias=False)
            self.proj = nn.Linear(rank, d, bias=False)
        else:
            self.fc = nn.Linear(d, hidden, bias=False)
            self.proj = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        if self.kind == "swiglu":
            a, b = self.fc(x).chunk(2, dim=-1)
            return self.proj(F.silu(a) * b)
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4.0, ln_mode="pre", qk_norm=False,
                 mlp_type="gelu", layer_scale=False):
        super().__init__()
        self.ln_mode = ln_mode
        self.ln1 = nn.LayerNorm(d)
        self.attn = Attn(d, heads, qk_norm)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = MLP(d, mlp_ratio, mlp_type)
        self.post_ln = nn.LayerNorm(d) if ln_mode == "post" else None
        self.ls1 = nn.Parameter(torch.full((d,), 1e-2)) if layer_scale else None
        self.ls2 = nn.Parameter(torch.full((d,), 1e-2)) if layer_scale else None

    def _mix(self, x, fn, ln, ls):
        h = ln(x)
        out = fn(h)
        if ls is not None:
            out = out * ls
        return x + out

    def forward(self, x):
        if self.ln_mode == "post":
            x = self.post_ln(x + self.attn(self.ln1(x)))
            x = self.post_ln(x + self.mlp(self.ln2(x)))
            return x
        x = self._mix(x, self.attn, self.ln1, self.ls1)
        x = self._mix(x, self.mlp, self.ln2, self.ls2)
        return x

    def mlp_only(self, x):
        return self._mix(x, self.mlp, self.ln2, self.ls2)


class TinyCls(nn.Module):
    def __init__(
        self, vocab: int = 32, n_classes: int = 10, seq_len: int = 40,
        d_model: int = 64, n_layers: int = 2, n_heads: int = 4,
        mlp_ratio: float = 4.0, ln_mode: str = "pre", factorized_emb: int = 0,
        qk_norm: bool = False, mlp_type: str = "gelu", layer_scale: bool = False,
        loop: str = "none", n_cycles: int = 1, pool: str = "mean",
        tied_pos: bool = True,
    ):
        super().__init__()
        self.loop, self.n_cycles, self.pool = loop, n_cycles, pool
        d_emb = factorized_emb or d_model
        self.tok = nn.Embedding(vocab, d_emb)
        self.emb_proj = nn.Identity() if d_emb == d_model else nn.Linear(d_emb, d_model, bias=False)
        self.pos = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([
            Block(d_model, n_heads, mlp_ratio, ln_mode, qk_norm, mlp_type, layer_scale)
            for _ in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes, bias=True)
        self.d_model, self.n_layers = d_model, n_layers
        self._init()

    def _init(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=0.02)

    def core_blocks(self):
        if self.loop == "middle":
            return self.blocks[:-1], self.blocks[-1:]
        return self.blocks, []

    def forward(self, idx):
        B, T = idx.shape
        x = self.emb_proj(self.tok(idx)) + self.pos(torch.arange(T, device=idx.device))[None]
        prelude, core = self.core_blocks()
        for b in prelude:
            x = b(x)
        for _ in range(self.n_cycles if self.loop != "none" else 1):
            for b in core:
                x = b(x)
        if self.loop == "mlp_only":
            for _ in range(max(0, self.n_cycles - 1)):
                for b in self.blocks:
                    x = b.mlp_only(x)
        h = self.ln_f(x)
        pooled = h.mean(dim=1) if self.pool == "mean" else h[:, -1]
        return self.head(pooled)

    # ---- accounting ---- #
    def param_counts(self) -> dict:
        block_ids = {id(p) for b in self.blocks for p in b.parameters()}
        core = sum(p.numel() for b in self.blocks for p in b.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"P_core": core, "P_all": total, "P_other": total - core}

    def flops_step(self, batch: int, seq_len: int) -> float:
        pc = self.param_counts()["P_core"]
        passes = self.n_layers
        if self.loop == "middle":
            passes = self.n_layers + (self.n_cycles - 1)
        elif self.loop == "mlp_only":
            passes = self.n_layers * self.n_cycles
        lin = 6.0 * batch * seq_len * (pc / max(1, self.n_layers)) * passes
        attn = 4.0 * batch * seq_len * seq_len * self.d_model * self.n_layers
        return lin + attn
