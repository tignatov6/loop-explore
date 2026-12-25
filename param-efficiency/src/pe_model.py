"""Configurable tiny transformer classifier for parameter-efficiency experiments.

Every switch is a candidate idea from the journal: the point is to change *how*
the parameters are spent while keeping the budget, data and schedule fixed.
Architectural families covered: normalisation, token mixing (attention / conv),
patchification, attention head sharing, cross-layer weight sharing, residual
initialisation, pooling and MLP activation.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """LayerNorm without mean subtraction and without bias: d params instead of 2d."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return self.w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)


def make_norm(d: int, kind: str) -> nn.Module:
    return RMSNorm(d) if kind == "rms" else nn.LayerNorm(d)


class Attn(nn.Module):
    """MHA / MQA / GQA, optional QK-norm and an optional parallel depthwise conv."""

    def __init__(self, d: int, heads: int, kv_heads: int = 0, qk_norm: bool = False,
                 conv_mixer: int = 0, norm: str = "ln", conv_dil: int = 1,
                 conv_layers: int = 1, conv_gate: bool = False, conv_only: bool = False,
                 conv_ks: str = "", pool_mix: int = 0):
        super().__init__()
        assert d % heads == 0
        assert (not conv_only) or conv_mixer, "conv_only needs a conv kernel"
        self.h, self.dk = heads, d // heads
        self.kvh = kv_heads or heads
        self.conv_only = conv_only
        if conv_only:
            # attention-free mixer: depthwise conv (local) + pointwise (channel)
            self.q = self.kv = None
            self.proj = nn.Linear(d, d, bias=False)
        else:
            self.q = nn.Linear(d, d, bias=False)
            self.kv = nn.Linear(d, 2 * self.kvh * self.dk, bias=False)
            self.proj = nn.Linear(d, d, bias=False)
        self.qk_norm = qk_norm
        if qk_norm:
            self.qn, self.kn = make_norm(self.dk, norm), make_norm(self.dk, norm)
        self.convs = None
        self.conv_gate = None
        self.pool_mix = None
        if conv_mixer and conv_ks:
            # multiscale bank: one depthwise conv per kernel size, outputs summed
            self.convs = nn.ModuleList([
                nn.Conv1d(d, d, kernel_size=int(k), groups=d,
                          padding=conv_dil * (int(k) // 2), dilation=conv_dil)
                for k in conv_ks.split(",")
            ])
            if conv_gate:
                self.conv_gate = nn.Conv1d(d, d, kernel_size=1, groups=d)
        elif conv_mixer:
            self.convs = nn.ModuleList([
                nn.Conv1d(d, d, kernel_size=conv_mixer, groups=d,
                          padding=conv_dil * (conv_mixer // 2), dilation=conv_dil)
                for _ in range(conv_layers)
            ])
            if conv_gate:
                self.conv_gate = nn.Conv1d(d, d, kernel_size=1, groups=d)
        if pool_mix:
            # cheap global mixing: broadcast the token mean (rank-`pool_mix` gain)
            self.pool_mix = nn.Linear(d, d, bias=False) if pool_mix > 1 else nn.Parameter(torch.zeros(d))

    def forward(self, x):
        B, T, D = x.shape
        if self.conv_only:
            h = x.transpose(1, 2)
            acc = self.convs[0](h)
            for c in self.convs[1:]:
                acc = acc + c(h)
            if self.conv_gate is not None:
                acc = acc * torch.sigmoid(self.conv_gate(h))
            if self.pool_mix is not None:
                g = h.mean(-1)
                g = g @ self.pool_mix.weight.T if self.pool_mix.__class__ is nn.Linear else g * self.pool_mix
                acc = acc + g.unsqueeze(-1)
            return self.proj(acc.transpose(1, 2))
        q = self.q(x).view(B, T, self.h, self.dk).transpose(1, 2)
        k, v = self.kv(x).chunk(2, dim=-1)
        k = k.view(B, T, self.kvh, self.dk).transpose(1, 2)
        v = v.view(B, T, self.kvh, self.dk).transpose(1, 2)
        if self.qk_norm:
            q, k = self.qn(q), self.kn(k)
        if self.kvh != self.h:                      # broadcast shared K/V heads
            rep = self.h // self.kvh
            k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = self.proj(out.transpose(1, 2).reshape(B, T, D))
        if self.convs is not None:                  # local mixing alongside global
            h = x.transpose(1, 2)
            acc = self.convs[0](h)
            for c in self.convs[1:]:
                acc = acc + c(h)
            if self.conv_gate is not None:
                acc = acc * torch.sigmoid(self.conv_gate(h))
            if self.pool_mix is not None:
                g = h.mean(-1)
                g = g @ self.pool_mix.weight.T if self.pool_mix.__class__ is nn.Linear else g * self.pool_mix
                acc = acc + g.unsqueeze(-1)
            out = out + acc.transpose(1, 2)
        return out


class MLP(nn.Module):
    """gelu | swiglu (params matched) | relu2 (Primer) | lowrank."""

    def __init__(self, d: int, ratio: float = 4.0, kind: str = "gelu"):
        super().__init__()
        hidden = max(8, int(d * ratio))
        self.kind = kind
        if kind == "swiglu":
            hidden = max(8, int(hidden * 2 / 3))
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
        h = self.fc(x)
        if self.kind == "relu2":
            return self.proj(F.relu(h) ** 2)
        return self.proj(F.gelu(h))


class Block(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4.0, ln_mode="pre", qk_norm=False,
                 mlp_type="gelu", layer_scale=False, kv_heads=0, conv_mixer=0,
                 norm="ln", zero_init=False, conv_dil=1, conv_layers=1, conv_gate=False,
                 conv_only=False, conv_ks="", pool_mix=0):
        super().__init__()
        self.ln_mode = ln_mode
        self.ln1 = make_norm(d, norm)
        self.attn = Attn(d, heads, kv_heads, qk_norm, conv_mixer, norm,
                         conv_dil, conv_layers, conv_gate, conv_only, conv_ks, pool_mix)
        self.ln2 = make_norm(d, norm)
        self.mlp = MLP(d, mlp_ratio, mlp_type)
        self.post_ln = make_norm(d, norm) if ln_mode == "post" else None
        self.ls1 = nn.Parameter(torch.full((d,), 1e-2)) if layer_scale else None
        self.ls2 = nn.Parameter(torch.full((d,), 1e-2)) if layer_scale else None
        if zero_init:                      # "skip-init": branches start at zero
            nn.init.zeros_(self.attn.proj.weight)
            nn.init.zeros_(self.mlp.proj.weight)

    def _mix(self, x, fn, ln, ls):
        out = fn(ln(x))
        if ls is not None:
            out = out * ls
        return x + out

    def forward(self, x):
        if self.ln_mode == "post":
            x = self.post_ln(x + self.attn(self.ln1(x)))
            return self.post_ln(x + self.mlp(self.ln2(x)))
        x = self._mix(x, self.attn, self.ln1, self.ls1)
        return self._mix(x, self.mlp, self.ln2, self.ls2)

    def mlp_only(self, x):
        return self._mix(x, self.mlp, self.ln2, self.ls2)


class TinyCls(nn.Module):
    def __init__(
        self, vocab: int = 32, n_classes: int = 10, seq_len: int = 40,
        d_model: int = 64, n_layers: int = 2, n_heads: int = 4,
        mlp_ratio: float = 4.0, ln_mode: str = "pre", factorized_emb: int = 0,
        qk_norm: bool = False, mlp_type: str = "gelu", layer_scale: bool = False,
        loop: str = "none", n_cycles: int = 1, pool: str = "mean",
        norm: str = "ln", kv_heads: int = 0, conv_mixer: int = 0,
        conv_dil: int = 1, conv_layers: int = 1, conv_gate: bool = False,
        conv_only: int = 0, conv_ks: str = "", pool_mix: int = 0,
        patch: int = 1, share_blocks: bool = False, zero_init: bool = False,
    ):
        super().__init__()
        self.loop, self.n_cycles, self.pool = loop, n_cycles, pool
        self.patch = patch
        self.depth = n_layers
        self.share = share_blocks

        d_emb = factorized_emb or d_model
        self.tok = nn.Embedding(vocab, d_emb)
        if patch > 1:
            # patchify: stride-`patch` conv over the embedded sequence
            assert seq_len % patch == 0
            self.patcher = nn.Conv1d(d_emb, d_model, kernel_size=patch, stride=patch)
            self.emb_proj = nn.Identity()
            t_out = seq_len // patch
        else:
            self.patcher = None
            self.emb_proj = nn.Identity() if d_emb == d_model else nn.Linear(d_emb, d_model, bias=False)
            t_out = seq_len
        self.pos = nn.Embedding(t_out, d_model)

        blk_kw = dict(heads=n_heads, mlp_ratio=mlp_ratio, ln_mode=ln_mode, qk_norm=qk_norm,
                      mlp_type=mlp_type, layer_scale=layer_scale, kv_heads=kv_heads,
                      conv_mixer=conv_mixer, norm=norm, zero_init=zero_init,
                      conv_dil=conv_dil, conv_layers=conv_layers, conv_gate=conv_gate,
                      conv_ks=conv_ks, pool_mix=pool_mix)
        if share_blocks:
            self.blocks = nn.ModuleList([Block(d_model, **blk_kw)])   # one block, reused
        else:
            self.blocks = nn.ModuleList([
                Block(d_model, **{**blk_kw,
                                  "conv_only": conv_only > 0 and i >= n_layers - conv_only})
                for i in range(n_layers)
            ])
            self.depth = n_layers
        self.ln_f = make_norm(d_model, norm)
        self.head = nn.Linear(d_model, n_classes, bias=True)
        if pool == "attn":
            self.pool_q = nn.Parameter(torch.zeros(d_model))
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
            elif isinstance(m, nn.Conv1d):
                nn.init.normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def _embed(self, idx):
        x = self.tok(idx)
        if self.patcher is not None:
            x = self.patcher(x.transpose(1, 2)).transpose(1, 2)
        else:
            x = self.emb_proj(x)
        return x + self.pos(torch.arange(x.shape[1], device=idx.device))[None]

    def forward(self, idx):
        x = self._embed(idx)
        blocks = list(self.blocks) * (self.depth if self.share else 1)
        if self.loop == "middle":
            prelude, core = blocks[:-1], blocks[-1:]
        else:
            prelude, core = blocks, []
        for b in prelude:
            x = b(x)
        for _ in range(self.n_cycles if self.loop != "none" else 1):
            for b in core:
                x = b(x)
        if self.loop == "mlp_only":
            for _ in range(max(0, self.n_cycles - 1)):
                for b in blocks:
                    x = b.mlp_only(x)
        h = self.ln_f(x)
        if self.pool == "mean":
            pooled = h.mean(dim=1)
        elif self.pool == "last":
            pooled = h[:, -1]
        else:                                   # attention pooling
            w = torch.softmax((h * self.pool_q).sum(-1) / (self.d_model ** 0.5), dim=1)
            pooled = (h * w.unsqueeze(-1)).sum(1)
        return self.head(pooled)

    # ---- accounting ---- #
    def param_counts(self) -> dict:
        core = sum(p.numel() for b in self.blocks for p in b.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"P_core": core, "P_all": total, "P_other": total - core}

    def flops_step(self, batch: int, seq_len: int) -> float:
        pc = self.param_counts()["P_core"]
        passes = self.depth
        if self.loop == "middle":
            passes = self.depth + (self.n_cycles - 1)
        elif self.loop == "mlp_only":
            passes = self.depth * self.n_cycles
        t = seq_len // self.patch
        lin = 6.0 * batch * t * (pc / max(1, self.depth)) * passes
        attn = 4.0 * batch * t * t * self.d_model * passes
        return lin + attn


# --------------------------------------------------------------------------- #
# Non-transformer baselines on the same tokens and the same budget.
# P_core keeps the same meaning: parameters of the sequence stack, excluding the
# token embedding and the classification head, so numbers stay comparable with
# TinyCls (whose P_core is the block stack only).
# --------------------------------------------------------------------------- #
class GRN(nn.Module):
    """Global Response Norm (ConvNeXt V2): per-channel scale from a global L2 summary."""

    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.gamma, self.beta = nn.Parameter(torch.zeros(d, 1)), nn.Parameter(torch.zeros(d, 1))
        self.eps = eps

    def forward(self, x):
        gx = torch.norm(x, p=2, dim=(1, 2), keepdim=True) / (x.shape[1] * x.shape[2])
        nx = gx / (gx.mean(dim=-1, keepdim=True) + self.eps)
        return self.gamma * (x * nx) + self.beta + x


class ConvBlock(nn.Module):
    """One conv block with optional gating (swiglu/geglu/glu), SE, GRN, norm, residual.

    Gated convolutions split the channel budget in half, so a swiglu block costs the
    same number of parameters as a plain Conv1d(d -> d, k): 2 * k * d * (d/2).
    """

    def __init__(self, d: int, k: int = 5, gate: str = "none", act: str = "gelu",
                 norm: str = "none", res: bool = False, se: int = 0, grn: bool = False,
                 dwsep: bool = False):
        super().__init__()
        self.gate, self.res = gate, res
        self.norm = nn.LayerNorm(d) if norm == "ln" else None
        h = d // 2 if gate in ("swiglu", "geglu", "glu") and d >= 8 else d
        pad = k // 2
        if gate in ("swiglu", "geglu", "glu"):
            self.a = nn.Conv1d(d, h, k, padding=pad)
            self.b = nn.Conv1d(d, h, k, padding=pad)
            self.out = nn.Conv1d(h, d, 1)      # project back: +d^2/2 params, ~10% over plain
        elif gate == "sglu":
            self.a = nn.Conv1d(d, d, k, padding=pad)
            self.b = nn.Conv1d(d, d, 1)          # cheap pointwise gate
            self.out = None
        elif dwsep:
            self.a = nn.Conv1d(d, d, k, padding=pad, groups=d)
            self.b = nn.Conv1d(d, d, 1)
            self.out = None
        else:
            self.a, self.b, self.out = nn.Conv1d(d, d, k, padding=pad), None, None
        self.act = {"silu": F.silu, "gelu": F.gelu, "sigmoid": torch.sigmoid}[act]
        self.se = None
        if se:
            self.se = nn.Sequential(nn.Conv1d(d, max(2, d // se), 1), nn.SiLU(),
                                    nn.Conv1d(max(2, d // se), d, 1), nn.Sigmoid())
        self.grn = GRN(d) if grn else None

    def forward(self, x):                      # x: (B, C, T)
        h = self.norm(x.transpose(1, 2)).transpose(1, 2) if self.norm is not None else x
        if self.gate == "sglu":
            h = self.a(h) * torch.sigmoid(self.b(h))
        elif self.b is not None and self.gate != "none":
            h = self.out(self.a(h) * self.act(self.b(h)))
        elif self.b is not None:
            h = self.b(self.a(h))
        else:
            h = self.a(h)
        if self.se is not None:
            h = h * self.se(h.mean(-1, keepdim=True))
        if self.grn is not None:
            h = self.grn(h)
        h = self.act(h) if self.gate == "none" else h
        return x + h if self.res else h


class TokenFFN(nn.Module):
    """Channel-mixing FFN that keeps the (B, C, T) layout the conv stack uses."""

    def __init__(self, d: int, kind: str = "swiglu", ratio: float = 2.0):
        super().__init__()
        hid = max(8, int(d * ratio))
        self.ln = nn.LayerNorm(d)
        self.kind = kind
        if kind == "swiglu":
            self.fc = nn.Linear(d, 2 * hid, bias=False)      # split into value/gate
            self.proj = nn.Linear(hid, d, bias=False)
        else:
            self.fc = nn.Linear(d, hid)
            self.proj = nn.Linear(hid, d)

    def forward(self, x):
        h = self.ln(x.transpose(1, 2))
        if self.kind == "swiglu":
            a, b = self.fc(h).chunk(2, dim=-1)
            h = self.proj(a * F.silu(b))
        else:
            h = self.proj(F.gelu(self.fc(h)))
        return x + h.transpose(1, 2)


class AltModel(nn.Module):
    """arch='mlp' | 'deepset' | 'cnn' | 'gru' | 'lstm'.

    mlp      - classic flatten-the-sequence MLP (position-aware, no weight sharing)
    deepset  - per-token MLP + mean pool (weight sharing over positions)
    cnn      - two Conv1d layers over tokens + mean/max pooling
    gru/lstm - recurrent stack, last hidden state
    """

    def __init__(self, vocab: int = 32, n_classes: int = 10, seq_len: int = 40,
                 d_model: int = 24, n_layers: int = 1, n_heads: int = 4,
                 mlp_ratio: float = 4.0, arch: str = "gru", pool: str = "mean",
                 cnn_k: int = 5, cnn_layers: int = 2, share_cnn: bool = False,
                 cnn_gate: str = "none", cnn_norm: str = "none", cnn_res: bool = False,
                 cnn_se: int = 0, cnn_grn: bool = False, cnn_dwsep: bool = False,
                 ffn: str = "none", ffn_ratio: float = 2.0,
                 **_unused):
        super().__init__()
        self.arch, self.d_model, self.n_layers = arch, d_model, n_layers
        self.depth = n_layers
        self.tok = nn.Embedding(vocab, d_model)
        self.pos = nn.Embedding(seq_len, d_model)
        self.seq_len = seq_len
        if arch == "mlp":
            hid = max(8, int(d_model * mlp_ratio))
            self.core = nn.Sequential(nn.Flatten(), nn.Linear(seq_len * d_model, hid),
                                      nn.GELU(), nn.Linear(hid, hid), nn.GELU())
            self.head = nn.Linear(hid, n_classes)
        elif arch == "deepset":
            hid = max(8, int(d_model * mlp_ratio))
            self.core = nn.Sequential(nn.Linear(d_model, hid), nn.GELU(),
                                      nn.Linear(hid, d_model), nn.GELU())
            self.head = nn.Linear(d_model, n_classes)
        elif arch == "cnn":
            k, nl = int(cnn_k), max(1, int(cnn_layers))
            def mk():
                _act = {"swiglu": "silu", "geglu": "gelu", "glu": "sigmoid"}.get(cnn_gate, "gelu")
                return ConvBlock(d_model, k, gate=cnn_gate, act=_act,
                                 norm=cnn_norm, res=cnn_res, se=cnn_se, grn=cnn_grn,
                                 dwsep=cnn_dwsep)
            blocks = [mk()] if share_cnn else [mk() for _ in range(nl)]
            body = []
            for i in range(nl):                      # depth = passes, params = one block if shared
                body += [blocks[0] if share_cnn else blocks[i]]
                if cnn_gate == "none" and not cnn_res:
                    body += [nn.GELU()]
            if ffn != "none":                        # ConvNeXt-style feed-forward after the convs
                body += [TokenFFN(d_model, kind=ffn, ratio=ffn_ratio)]
            self.core = nn.Sequential(*body)
            self.n_passes = nl
            self.head = nn.Linear(2 * d_model, n_classes)
        elif arch in ("gru", "lstm"):
            rnn = nn.GRU if arch == "gru" else nn.LSTM
            self.core = rnn(d_model, d_model, num_layers=max(1, n_layers), batch_first=True)
            self.head = nn.Linear(d_model, n_classes)
        else:
            raise ValueError(arch)
        self.head = self.head if hasattr(self, "head") else None

    def forward(self, x):
        e = self.tok(x) + self.pos(torch.arange(x.shape[1], device=x.device))[None]
        if self.arch in ("gru", "lstm"):
            out, _ = self.core(e)
            h = out[:, -1]
        elif self.arch == "cnn":
            h = self.core(e.transpose(1, 2))
            h = torch.cat([h.mean(-1), h.amax(-1)], dim=-1)
        elif self.arch == "deepset":
            h = self.core(e).mean(1)
        else:
            h = self.core(e)
        return self.head(h)

    def param_counts(self) -> dict:
        core = sum(p.numel() for p in self.core.parameters())
        total = sum(p.numel() for p in self.parameters())
        return {"P_core": core, "P_all": total, "P_other": total - core}

    def flops_step(self, batch: int, seq_len: int) -> float:
        return 6.0 * batch * seq_len * float(self.param_counts()["P_core"])


def build_model(cfg: dict, vocab: int, seq_len: int):
    """Factory: cfg['arch'] selects a non-transformer baseline, else TinyCls."""
    arch = cfg.get("arch", "transformer")
    if arch in ("mlp", "deepset", "cnn", "gru", "lstm"):
        return AltModel(vocab=vocab, seq_len=seq_len, **cfg)
    return TinyCls(vocab=vocab, seq_len=seq_len, **cfg)
