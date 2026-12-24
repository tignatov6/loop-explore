"""Pre-norm transformer with RoPE and pluggable loop structures.

Loop types (all share the same block module stack of `n_layers` blocks, so at
N=1 every loop type degenerates to the plain base transformer):

- base:           standard L blocks, no repetition.
- full_stack:     the whole stack of L blocks is applied N times (weights
                  shared between repeats).
- middle_block:   prelude (P blocks) -> cyclic core (C blocks) x N -> coda (D blocks).
- per_layer:      each block is applied N times in a row: b0^N, b1^N, ... .
- mlp_only:       attention is applied once (one standard transformer pass =
                  the prelude), then the MLPs of all layers are swept (N-1)
                  extra times.  A "cycle" is one MLP sweep; cycle 1 is the
                  prelude pass.  => at N=1 identical to base.

Adaptive stopping (middle_block / mlp_only only) drives the number of cycles:

- branch mode (eval, convergence stopper): the stopper's hard decision ends
  the loop; unused cycles are never computed.
- blend mode (training of learned stoppers): all Nmax cycles are computed and
  combined ACT-style
      x <- (1 - y) * x_prev + y * x_next
  where y is the straight-through "continue" weight, so the LM loss trains the
  stopper while the hard decision at eval time really skips cycles.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stoppers import Stopper


# --------------------------------------------------------------------------- #
# RoPE
# --------------------------------------------------------------------------- #
def build_rope(head_dim: int, max_pos: int, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_pos).float()
    freqs = torch.outer(t, inv_freq)  # [T, head_dim/2] - one freq per (2i, 2i+1) pair
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x: [B, H, T, D]; cos/sin: [T, D]."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos = cos[None, None, :, :]
    sin = sin[None, None, :, :]
    out = torch.empty_like(x)
    out[..., 0::2] = x1 * cos - x2 * sin
    out[..., 1::2] = x1 * sin + x2 * cos
    return out


# --------------------------------------------------------------------------- #
# Building blocks
# --------------------------------------------------------------------------- #
class Attention(nn.Module):
    def __init__(self, dim: int, n_heads: int):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, D)
        return self.proj(out)


class MLP(nn.Module):
    def __init__(self, dim: int, mlp_ratio: int = 4):
        super().__init__()
        hidden = dim * mlp_ratio
        self.fc = nn.Linear(dim, hidden)
        self.proj = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(F.gelu(self.fc(x)))


class Block(nn.Module):
    """Pre-norm transformer block; attn_step / mlp_step allow separate control."""

    def __init__(self, dim: int, n_heads: int, mlp_ratio: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, n_heads)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = MLP(dim, mlp_ratio)

    def attn_step(self, x, cos, sin):
        return x + self.attn(self.ln1(x), cos, sin)

    def mlp_step(self, x):
        return x + self.mlp(self.ln2(x))

    def forward(self, x, cos, sin):
        return self.mlp_step(self.attn_step(x, cos, sin))


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class LoopTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        dim: int = 128,
        n_layers: int = 4,
        n_heads: int = 4,
        mlp_ratio: int = 4,
        block_size: int = 128,
        tie_embeddings: bool = True,
        loop_type: str = "base",
        n_cycles: int = 1,
        prelude_layers: int = 1,
        core_layers: int = 2,
        coda_layers: int = 1,
    ):
        super().__init__()
        assert loop_type in {"base", "full_stack", "middle_block", "per_layer", "mlp_only"}
        if loop_type == "middle_block":
            assert prelude_layers + core_layers + coda_layers == n_layers, (
                f"middle_block split {prelude_layers}+{core_layers}+{coda_layers} != {n_layers}"
            )
        self.vocab_size = vocab_size
        self.dim = dim
        self.n_layers = n_layers
        self.block_size = block_size
        self.loop_type = loop_type
        self.n_cycles = n_cycles
        self.tie_embeddings = tie_embeddings

        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList([Block(dim, n_heads, mlp_ratio) for _ in range(n_layers)])
        if loop_type == "middle_block":
            self.i_prelude = prelude_layers
            self.i_core_end = prelude_layers + core_layers
        self.ln_f = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab_size, bias=False)
        if tie_embeddings:
            self.head.weight = self.tok_emb.weight

        cos, sin = build_rope(dim // n_heads, block_size)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init_weights)
        for name, p in self.named_parameters():
            if name.endswith("attn.proj.weight") or name.endswith("mlp.proj.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * n_layers))

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    # ---------------- helpers ---------------- #
    def _state_and_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.ln_f(x)
        logits = F.linear(h, self.tok_emb.weight if self.tie_embeddings else self.head.weight)
        return h.mean(dim=1), logits

    def _token_states(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-position normed state [B,T,dim] and logits [B,T,V]."""
        h = self.ln_f(x)
        w = self.tok_emb.weight if self.tie_embeddings else self.head.weight
        return h, F.linear(h, w)

    def final_logits(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln_f(x)
        return F.linear(h, self.tok_emb.weight if self.tie_embeddings else self.head.weight)

    def adaptive_supported(self) -> bool:
        return self.loop_type in {"middle_block", "mlp_only"}

    # ---------------- cycle runners ---------------- #
    def _run_middle_cycle(self, x, core, cos, sin):
        for b in core:
            x = b(x, cos, sin)
        return x

    def _run_mlp_sweep(self, x, blocks):
        for b in blocks:
            x = b.mlp_step(x)
        return x

    def _obs(self, x: torch.Tensor, k: int | None):
        """State+logits for the stopping rule, optionally on k strided positions.

        The full [B,T,V] projection every cycle is what dominated the cost in
        Stage C (O(T*V)); deciding on a strided subsample keeps the rule
        unbiased in expectation and cuts that cost by T/k.
        """
        if k and k < x.size(1):
            step = max(1, x.size(1) // k)
            return self._state_and_logits(x[:, ::step][:, :k])
        return self._state_and_logits(x)

    def _adaptive_tokens(self, x, step_fn, stopper, info: dict, last_only: bool = False):
        """Per-position (or last-position-only) early exit.

        Positions are frozen via a mask once they stop, so every position gets
        its own depth. Note that on a dense tensor the FLOPs are NOT reduced by
        freezing - the cycle still runs for the whole batch. Time is only saved
        when all positions have stopped (and, at generation, because with
        last_only=True the stopping rule looks at 1 position instead of T).
        """
        B, T = x.shape[:2]
        if stopper.needs_ref:
            h0, p0 = self._token_states(x)
            stopper.set_ref(h0.mean(dim=1), p0)

        x = step_fn(x)
        cycles = torch.ones(B, T, dtype=torch.float32)
        active = torch.ones(B, T, dtype=torch.bool)
        t = 1
        while True:
            h, p = self._token_states(x)
            if last_only:
                stop = stopper.observe_tokens(h[:, -1:], p[:, -1:], t)[:, 0]   # [B]
                active = active & ~stop.unsqueeze(1)
            else:
                stop = stopper.observe_tokens(h, p, t)                         # [B,T]
                active = active & ~stop
            info["cycle_log"].append(stopper.last_diagnostics())
            if not bool(active.any()) or t >= stopper.Nmax:
                break
            t += 1
            cycles = cycles + active.to(cycles.dtype)
            nxt = step_fn(x)
            x = torch.where(active.unsqueeze(-1), nxt, x)

        per_tok = cycles.mean(dim=0)
        info["cycles"] = float(cycles.mean())
        info["cycles_per_token"] = per_tok
        info["token_cycle_hist"] = {
            int(k): int(v) for k, v in zip(*torch.unique(per_tok.round(), return_counts=True))
        }
        return x

    # ---------------- forward ---------------- #
    def forward(
        self,
        idx: torch.Tensor,
        targets: torch.Tensor | None = None,
        stopper: Stopper | None = None,
        n_cycles: int | None = None,
        adaptive_mode: str = "branch",
        obs_last_only: bool = False,
        obs_positions: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None, dict]:
        """
        Returns (logits, loss, info).

        adaptive_mode:
          "branch" - stopper's hard decision ends the loop (eval / convergence).
          "blend"  - training of learned stoppers: all Nmax cycles are computed,
                     states are combined ACT-style with the ST continue weight.
          "branch_token" - per-position exit: each token gets its own depth
                     (eval / deploy metric). obs_last_only=True makes the rule
                     look only at the final position - the deploy semantics for
                     autoregressive decoding, and T times cheaper.
        """
        B, T = idx.shape
        assert T <= self.block_size
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        x = self.tok_emb(idx)

        info: dict = {"cycles": 0, "cycle_log": []}
        controlled = stopper is not None and stopper.controls
        if controlled:
            assert self.adaptive_supported(), (
                f"adaptive stopping not supported for loop_type={self.loop_type}"
            )
            if adaptive_mode == "blend":
                assert stopper.learned, "blend mode requires a learned stopper"
            stopper.reset()

        lt = self.loop_type

        if lt == "base":
            for b in self.blocks:
                x = b(x, cos, sin)
            info["cycles"] = 1

        elif lt == "full_stack":
            N = n_cycles if n_cycles is not None else self.n_cycles
            for _ in range(N):
                for b in self.blocks:
                    x = b(x, cos, sin)
            info["cycles"] = N

        elif lt == "per_layer":
            N = n_cycles if n_cycles is not None else self.n_cycles
            for b in self.blocks:
                for _ in range(N):
                    x = b(x, cos, sin)
            info["cycles"] = N

        elif lt == "middle_block":
            prelude = self.blocks[: self.i_prelude]
            core = self.blocks[self.i_prelude : self.i_core_end]
            coda = self.blocks[self.i_core_end :]
            for b in prelude:
                x = b(x, cos, sin)
            if not controlled:
                N = n_cycles if n_cycles is not None else self.n_cycles
                for _ in range(N):
                    x = self._run_middle_cycle(x, core, cos, sin)
                info["cycles"] = N
            elif adaptive_mode == "branch_token":
                x = self._adaptive_tokens(
                    x, lambda z: self._run_middle_cycle(z, core, cos, sin),
                    stopper, info, last_only=obs_last_only,
                )
            else:
                if stopper.needs_ref:
                    s0, p0 = self._obs(x, obs_positions)  # after prelude
                    stopper.set_ref(s0, p0)
                # ---- cycle 1 ----
                x = self._run_middle_cycle(x, core, cos, sin)
                t = 1
                s, p = self._obs(x, obs_positions)
                dec = stopper.observe(s, p, t)
                info["cycle_log"].append(stopper.last_diagnostics())
                if adaptive_mode == "blend":
                    while t < stopper.Nmax:
                        nxt = self._run_middle_cycle(x, core, cos, sin)
                        x = (1.0 - dec.y) * x + dec.y * nxt  # y = continue weight
                        t += 1
                        s, p = self._obs(x, obs_positions)
                        dec = stopper.observe(s, p, t)
                        info["cycle_log"].append(stopper.last_diagnostics())
                else:
                    while not dec.stop and t < stopper.Nmax:
                        x = self._run_middle_cycle(x, core, cos, sin)
                        t += 1
                        s, p = self._obs(x, obs_positions)
                        dec = stopper.observe(s, p, t)
                        info["cycle_log"].append(stopper.last_diagnostics())
                info["cycles"] = _cycles_from_path(stopper.hard_path, stopper.Nmax)
            for b in coda:
                x = b(x, cos, sin)

        elif lt == "mlp_only":
            # cycle 1 = prelude: one standard pass (attn once + mlp once per layer)
            for b in self.blocks:
                x = b.attn_step(x, cos, sin)
                x = b.mlp_step(x)
            if not controlled:
                N = n_cycles if n_cycles is not None else self.n_cycles
                for _ in range(max(0, N - 1)):
                    x = self._run_mlp_sweep(x, self.blocks)
                info["cycles"] = N
            elif adaptive_mode == "branch_token":
                x = self._adaptive_tokens(
                    x, lambda z: self._run_mlp_sweep(z, self.blocks),
                    stopper, info, last_only=obs_last_only,
                )
            else:
                if stopper.needs_ref:
                    s0, p0 = self._state_and_logits(self.tok_emb(idx))  # cycle 0
                    stopper.set_ref(s0, p0)
                t = 1
                s, p = self._obs(x, obs_positions)
                dec = stopper.observe(s, p, t)
                info["cycle_log"].append(stopper.last_diagnostics())
                if adaptive_mode == "blend":
                    while t < stopper.Nmax:
                        nxt = self._run_mlp_sweep(x, self.blocks)
                        x = (1.0 - dec.y) * x + dec.y * nxt
                        t += 1
                        s, p = self._obs(x, obs_positions)
                        dec = stopper.observe(s, p, t)
                        info["cycle_log"].append(stopper.last_diagnostics())
                else:
                    while not dec.stop and t < stopper.Nmax:
                        x = self._run_mlp_sweep(x, self.blocks)
                        t += 1
                        s, p = self._obs(x, obs_positions)
                        dec = stopper.observe(s, p, t)
                        info["cycle_log"].append(stopper.last_diagnostics())
                info["cycles"] = _cycles_from_path(stopper.hard_path, stopper.Nmax)

        info["final_state"] = x          # for offline halting-label collection
        logits = self.final_logits(x)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, info


def _cycles_from_path(hard_path: list[bool], nmax: int) -> int:
    """Number of cycles implied by hard stop decisions (first True => stop)."""
    for i, stopped in enumerate(hard_path, start=1):
        if stopped:
            return i
    return nmax
