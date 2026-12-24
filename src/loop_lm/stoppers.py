"""Stopping rules for adaptive looped transformers.

Interface (see model.py for how it is driven):

    stopper.reset()                        # start of every forward
    stopper.set_ref(s0, p0)                # reference before cycle 1 (needs_ref)
    stopper.observe(s_t, p_t, t) -> StopDecision
    stopper.last_diagnostics()             # dict for logging
    stopper.expected_cycles() -> Tensor|None   # soft E[cycles] for the penalty

StopDecision carries:
    stop : bool          - hard decision (used in *branch* mode: eval / non-learned)
    y    : Tensor        - ST "continue" weight (used in *blend* mode: training of
                           learned stoppers).  Blend mode always computes all
                           Nmax cycles and combines states as
                               x <- (1 - y) * x_prev + y * x_next
                           (ACT-style), so the LM loss backpropagates into the
                           stopper through the straight-through weight while the
                           hard decision at eval time actually skips cycles.

Training of learned stoppers therefore optimises
    L = L_CE + lambda * E[cycles]
with E[cycles] = sum_t P(reach cycle t), P(reach 1)=1, P(reach t+1)=P(reach t)*(1-p_t),
p_t = stop probability.  The LM body additionally trains on variable-length
trajectories (random N during warmup) to handle the distribution shift.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class StopDecision:
    stop: bool                 # hard stop decision
    y: torch.Tensor            # continue weight (ST if learned, else constant)


class Stopper:
    controls: bool = False   # drives the loop in forward()
    learned: bool = False    # has parameters / ST gradient
    needs_ref: bool = False

    def __init__(self, nmax: int = 4, min_cycles: int = 1):
        self.Nmax = nmax
        self.min_cycles = min_cycles
        self._diag: dict = {}
        self.hard_path: list[bool] = []   # stop decisions per cycle (for logging)

    def reset(self) -> None:
        self._diag = {}
        self.hard_path = []
        self._prev_state = None
        self._prev_logits = None
        self._soft_exp = None
        self._reach = None

    def set_ref(self, state: torch.Tensor, logits: torch.Tensor) -> None:
        self._prev_state = state
        self._prev_logits = logits

    def observe(self, state: torch.Tensor, logits: torch.Tensor, cycle: int) -> StopDecision:
        raise NotImplementedError

    def observe_tokens(self, h: torch.Tensor, logits: torch.Tensor, cycle: int):
        """Per-position decision. h/logits are [B,T,*]; returns a bool mask [B,T].

        Positions that already stopped are frozen by the caller, so this only
        has to answer "may this position stop now?" once per cycle.
        """
        raise NotImplementedError("per-token stopping not implemented for this stopper")

    def supports_per_token(self) -> bool:
        return type(self).observe_tokens is not Stopper.observe_tokens

    def last_diagnostics(self) -> dict:
        return dict(self._diag)

    def expected_cycles(self) -> torch.Tensor | None:
        return None

    def parameters(self):
        """Parameters of any nn.Module sub-components (learned stoppers)."""
        for v in vars(self).values():
            if isinstance(v, nn.Module):
                yield from v.parameters()

    # ---- shared helpers -------------------------------------------------- #
    @staticmethod
    def _kl_and_stab(prev_logits, logits):
        """Mean KL(prev||cur) and argmax stability, averaged over batch & positions."""
        B, T, V = logits.shape
        kl = F.kl_div(
            F.log_softmax(logits, dim=-1),
            F.log_softmax(prev_logits, dim=-1),
            log_target=True,
            reduction="sum",
        ) / (B * T)
        stab = (logits.argmax(-1) == prev_logits.argmax(-1)).float().mean()
        return kl, stab

    @staticmethod
    def _const(y: float, ref: torch.Tensor) -> torch.Tensor:
        return torch.tensor(y, dtype=ref.dtype, device=ref.device)


class FixedStopper(Stopper):
    """Fixed N; does not control the loop (model uses its configured N)."""

    controls = False

    def __init__(self, n_cycles: int):
        super().__init__(nmax=n_cycles, min_cycles=n_cycles)
        self.n_cycles = n_cycles

    def observe(self, state, logits, cycle: int) -> StopDecision:
        stop = cycle >= self.n_cycles
        return StopDecision(stop=stop, y=self._const(float(not stop), logits))


class ConvergenceStopper(Stopper):
    """Stop when the next-token distribution stops changing.

    mode: kl | argmax | or | and   (spec: KL < eps ИЛИ стабильность argmax)
    """

    controls = True
    needs_ref = True

    def __init__(
        self,
        nmax: int = 4,
        min_cycles: int = 1,
        mode: str = "or",
        eps_kl: float = 1e-3,
        argmax_frac: float = 0.995,
    ):
        super().__init__(nmax, min_cycles)
        self.mode = mode
        self.eps_kl = eps_kl
        self.argmax_frac = argmax_frac

    def observe(self, state, logits, cycle: int) -> StopDecision:
        kl, stab = self._kl_and_stab(self._prev_logits, logits)
        self._prev_state, self._prev_logits = state, logits
        self._diag = {"kl": float(kl.detach()), "argmax_stab": float(stab.detach())}
        if cycle < self.min_cycles:
            self.hard_path.append(False)
            return StopDecision(stop=False, y=self._const(1.0, logits))
        hit_kl = bool(kl < self.eps_kl)
        hit_stab = bool(stab >= self.argmax_frac)
        if self.mode == "kl":
            stop = hit_kl
        elif self.mode == "argmax":
            stop = hit_stab
        elif self.mode == "and":
            stop = hit_kl and hit_stab
        else:  # "or"
            stop = hit_kl or hit_stab
        self.hard_path.append(stop)
        return StopDecision(stop=stop, y=self._const(float(not stop), logits))

    def observe_tokens(self, h: torch.Tensor, logits: torch.Tensor, cycle: int) -> torch.Tensor:
        """Per-position stop mask [B,T] from per-position KL / argmax stability."""
        prev = self._prev_logits
        kl = F.kl_div(
            F.log_softmax(logits, dim=-1),
            F.log_softmax(prev, dim=-1),
            log_target=True,
            reduction="none",
        ).sum(-1)                                     # [B,T]
        stab = (logits.argmax(-1) == prev.argmax(-1)).to(logits.dtype)   # [B,T]
        self._prev_state, self._prev_logits = h, logits

        hit_kl = kl < self.eps_kl
        hit_stab = stab >= self.argmax_frac
        if self.mode == "kl":
            stop = hit_kl
        elif self.mode == "argmax":
            stop = hit_stab
        elif self.mode == "and":
            stop = hit_kl & hit_stab
        else:  # "or"
            stop = hit_kl | hit_stab
        if cycle < self.min_cycles:
            stop = torch.zeros_like(stop)

        self._diag = {
            "kl": float(kl.mean()),
            "kl_p90": float(kl.flatten().quantile(0.9)),
            "argmax_stab": float(stab.mean()),
            "stop_frac": float(stop.to(logits.dtype).mean()),
        }
        self.hard_path.append(bool(stop.all()))
        return stop


# --------------------------------------------------------------------------- #
# Learned stoppers (straight-through)
# --------------------------------------------------------------------------- #
class _LearnedStopperBase(Stopper):
    controls = True
    learned = True

    def __init__(
        self,
        nmax: int = 4,
        min_cycles: int = 1,
        penalty_lambda: float = 0.01,
        threshold: float = 0.5,
    ):
        super().__init__(nmax, min_cycles)
        self.penalty_lambda = penalty_lambda
        self.threshold = threshold

    def _logit_from_input(self, inp: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def _soft_p(self, inp: torch.Tensor, cycle: int) -> torch.Tensor:
        """Stop probability p_t (+ expected-cycles bookkeeping)."""
        logit = self._logit_from_input(inp).mean()  # batch-level decision
        p = torch.sigmoid(logit)
        if self._soft_exp is None:
            self._soft_exp = torch.zeros((), device=logit.device)
            self._reach = torch.ones((), device=logit.device)
        self._soft_exp = self._soft_exp + self._reach
        if cycle < self.Nmax:
            p_eff = p if cycle >= self.min_cycles else p * 0.0  # cannot stop yet
            self._reach = self._reach * (1.0 - p_eff)
        self._diag = {"p_stop": float(p.detach())}
        return p

    def observe(self, state, logits, cycle: int) -> StopDecision:
        p = self._soft_p(state, cycle)
        if not torch.is_grad_enabled():
            stop = bool(p > self.threshold) and cycle >= self.min_cycles
            self.hard_path.append(stop)
            return StopDecision(stop=stop, y=self._const(float(not stop), p))
        # straight-through: hard continue/stop in forward, soft gradient
        y_soft = 1.0 - p                       # continue probability
        y_hard = (y_soft > (1.0 - self.threshold)).to(y_soft.dtype)
        if cycle < self.min_cycles:
            y_hard = torch.ones_like(y_hard)
        y = y_hard - y_soft.detach() + y_soft  # ST continue weight
        stop = bool(y_hard == 0)
        self.hard_path.append(stop)
        return StopDecision(stop=stop, y=y)

    def expected_cycles(self) -> torch.Tensor | None:
        return self._soft_exp


class LearnedGateStopper(_LearnedStopperBase):
    """Tiny MLP head on the mean-pooled final-norm state -> stop probability."""

    def __init__(self, dim: int, hidden: int = 32, **kw):
        super().__init__(**kw)
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, 1),
        )
        # bias => p(stop) ~ 0.12 at start: keep looping until the penalty
        # teaches the head where stopping is cheap.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.constant_(self.head[-1].bias, -2.0)

    def _logit_from_input(self, state: torch.Tensor) -> torch.Tensor:
        return self.head(state)

    def observe_tokens(self, h: torch.Tensor, logits: torch.Tensor, cycle: int) -> torch.Tensor:
        p = torch.sigmoid(self.head(h))               # [B,T,1] - per position
        p = p.squeeze(-1)
        self._diag = {"p_stop": float(p.mean()), "p_stop_std": float(p.std())}
        stop = (p > self.threshold) & (cycle >= self.min_cycles)
        self.hard_path.append(bool(stop.all()))
        return stop


class _ConvStopperBase(_LearnedStopperBase):
    """Causal 1D-conv over the per-cycle feature trajectory -> stop probability."""

    needs_ref = True

    def __init__(self, in_dim: int, channels: int = 16, kernel: int = 3, **kw):
        super().__init__(**kw)
        self.in_dim = in_dim
        self.channels = channels
        self.kernel = kernel
        self.input_norm = nn.LayerNorm(in_dim)
        self.conv1 = nn.Conv1d(in_dim, channels, kernel)
        self.conv2 = nn.Conv1d(channels, channels, kernel)
        self.out_head = nn.Sequential(
            nn.Linear(channels, channels), nn.GELU(), nn.Linear(channels, 1)
        )
        nn.init.zeros_(self.out_head[-1].weight)
        nn.init.constant_(self.out_head[-1].bias, -2.0)

    def _features(self, state, logits) -> torch.Tensor:  # [B, in_dim]
        raise NotImplementedError

    def _logit_from_input(self, _state) -> torch.Tensor:
        # trajectory already accumulated in self._traj by observe()
        seq = torch.stack(self._traj, dim=2)  # [B, in_dim, t]
        seq = self.input_norm(seq.transpose(1, 2)).transpose(1, 2)
        x = F.pad(seq, (self.kernel - 1, 0))          # left pad => causal
        x = F.gelu(self.conv1(x))
        x = F.pad(x, (self.kernel - 1, 0))
        x = F.gelu(self.conv2(x))
        last = x[:, :, -1]                            # [B, C] newest cycle only
        return self.out_head(last)                    # [B, 1]

    def observe(self, state, logits, cycle: int) -> StopDecision:
        self._traj.append(self._features(state, logits))
        return super().observe(state, logits, cycle)

    def reset(self) -> None:
        super().reset()
        self._traj: list[torch.Tensor] = []


class ConvTrajectoryStopper(_ConvStopperBase):
    """Learned compression matrix dim -> compress_dim + causal conv."""

    needs_ref = False

    def __init__(self, dim: int, compress_dim: int = 12, **kw):
        super().__init__(in_dim=compress_dim, **kw)
        self.compress = nn.Linear(dim, compress_dim, bias=False)

    def _features(self, state, logits) -> torch.Tensor:
        return self.compress(state)


class ConvManualStopper(_ConvStopperBase):
    """Same conv head, but fed hand-crafted features instead of learned
    compression: [||ds||, cos(s_t, s_{t-1}), KL(p_{t-1}||p_t), argmax stab],
    unbounded inputs squashed to [0,1] with x/(1+x)."""

    def __init__(self, **kw):
        super().__init__(in_dim=4, **kw)

    def _features(self, state, logits) -> torch.Tensor:
        kl, stab = self._kl_and_stab(self._prev_logits, logits)
        ds = (state - self._prev_state).norm(dim=-1)  # [B]
        cos = F.cosine_similarity(state, self._prev_state, dim=-1)
        self._prev_state, self._prev_logits = state, logits
        return torch.stack(
            [
                ds / (1.0 + ds),
                cos.clamp(0, 1),
                (kl / (1.0 + kl)).expand_as(ds),
                stab.expand_as(ds),
            ],
            dim=-1,
        )


def build_stopper(cfg: dict, dim: int, n_cycles_fixed: int = 1) -> Stopper:
    """cfg = config['stopper'] section; dim = model dim."""
    st = cfg.get("type", "fixed")
    nmax = int(cfg.get("Nmax", 4))
    min_cycles = int(cfg.get("min_cycles", 1))
    if st == "fixed":
        return FixedStopper(n_cycles=int(cfg.get("N", n_cycles_fixed)))
    if st == "oracle_gate":
        # supervised halting head trained offline from an any-time trunk
        from .oracle import OracleGateStopper, load_head

        head, _stats = load_head(cfg["path"])
        return OracleGateStopper(
            head=head,
            nmax=nmax,
            min_cycles=min_cycles,
            threshold=float(cfg.get("threshold", 0.5)),
        )
    if st == "convergence":
        return ConvergenceStopper(
            nmax=nmax,
            min_cycles=min_cycles,
            mode=cfg.get("mode", "or"),
            eps_kl=float(cfg.get("eps_kl", 1e-3)),
            argmax_frac=float(cfg.get("argmax_frac", 0.995)),
        )
    if st == "learned_gate":
        return LearnedGateStopper(
            dim=dim,
            hidden=int(cfg.get("gate_hidden", 32)),
            nmax=nmax,
            min_cycles=min_cycles,
            penalty_lambda=float(cfg.get("penalty_lambda", 0.01)),
        )
    if st == "conv_trajectory":
        return ConvTrajectoryStopper(
            dim=dim,
            compress_dim=int(cfg.get("compress_dim", 12)),
            channels=int(cfg.get("conv_channels", 16)),
            kernel=int(cfg.get("conv_kernel", 3)),
            nmax=nmax,
            min_cycles=min_cycles,
            penalty_lambda=float(cfg.get("penalty_lambda", 0.01)),
        )
    if st == "conv_manual":
        return ConvManualStopper(
            channels=int(cfg.get("conv_channels", 16)),
            kernel=int(cfg.get("conv_kernel", 3)),
            nmax=nmax,
            min_cycles=min_cycles,
            penalty_lambda=float(cfg.get("penalty_lambda", 0.01)),
        )
    raise ValueError(f"unknown stopper type: {st}")
