"""oracle_gate: supervised halting on offline depth labels.

The ACT-style penalty (lambda * E[cycles]) mixes two objectives: *whether* this
token is done, and *how much* it costs to keep looping. At lambda=0.003 the
optimum collapses onto a marginal stopping prior (the previous experiment showed
three of four learned runs stopping at cycle 1), because the penalty is the same
for every token.

This module separates them. From a trained any-time trunk we compute, per token
position, the cross-entropy at every depth, and label the depth d* = the first
depth where the CE gain of one more cycle drops below delta. Then a small head is
trained by plain supervised learning to predict d* (or "may stop now") from
hand-crafted per-cycle features plus the depth. There is no penalty term and no
straight-through estimator: the head is a classifier, so it cannot trade halting
against priority.

If this does not beat the training-free convergence criterion, learned halting on
this corpus can be closed as a direction (plan, decision rule 4).

Usage (after a trunk checkpoint exists):
  python scripts/train_oracle_gate.py --ckpt logs_stageA/a_mid_n4/ckpt_006000.pt \
      --config configs/stageA/a_mid_n4.yaml --out data/oracle_mid_n4.pt --delta 0.03
"""
from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from .stoppers import Stopper, StopDecision


# --------------------------------------------------------------------------- #
def handcrafted_features(state, prev_state, logits, prev_logits) -> torch.Tensor:
    """[||ds||, cos(s,s_prev), KL(p_prev||p), argmax stability] per position.

    state/logits are [B,T,*]; returns [B,T,4].
    """
    ds = (state - prev_state).norm(dim=-1, keepdim=True)
    cos = F.cosine_similarity(state, prev_state, dim=-1, eps=1e-8).unsqueeze(-1)
    kl = F.kl_div(
        F.log_softmax(logits, dim=-1), F.log_softmax(prev_logits, dim=-1),
        log_target=True, reduction="none",
    ).sum(-1, keepdim=True)
    stab = (logits.argmax(-1) == prev_logits.argmax(-1)).to(state.dtype).unsqueeze(-1)
    return torch.cat([ds, cos, kl, stab], dim=-1)


class OracleHead(nn.Module):
    """Linear classifier on [features..., depth/Nmax] -> P(this is the last needed cycle)."""

    def __init__(self, in_dim: int = 4, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim + 1, hidden), nn.GELU(), nn.Linear(hidden, 1)
        )

    def forward(self, feats: torch.Tensor, depth_frac: torch.Tensor) -> torch.Tensor:
        x = torch.cat([feats, depth_frac.unsqueeze(-1)], dim=-1)
        return self.net(x).squeeze(-1)


# --------------------------------------------------------------------------- #
@torch.no_grad()
def collect_labels(
    model, ds, nmax: int, delta: float, batch_size: int = 8, n_batches: int = 40,
    device: str = "cpu",
) -> dict:
    """Run the trunk at every depth and label the first depth with gain < delta."""
    model.eval()
    feats_all, depth_all, label_all, gain_all = [], [], [], []
    ce_by_depth: dict[int, list[torch.Tensor]] = {d: [] for d in range(1, nmax + 1)}
    feat_by_depth: dict[int, list[torch.Tensor]] = {d: [] for d in range(1, nmax + 1)}

    for i, (xb, yb) in enumerate(ds.iter_batches(batch_size)):
        if i >= n_batches:
            break
        prev_state = prev_logits = None
        for d in range(1, nmax + 1):
            logits, _, info = model(xb, n_cycles=d)
            x = info["final_state"]
            state, _ = model._token_states(x)                       # [B,T,dim]
            ce = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), yb.reshape(-1), reduction="none"
            ).view(xb.shape)                                        # [B,T]
            ce_by_depth[d].append(ce)
            if prev_state is not None:
                feat_by_depth[d].append(handcrafted_features(state, prev_state, logits, prev_logits))
            else:  # depth 1 has no previous cycle: zeros are a valid "no evidence" input
                feat_by_depth[d].append(torch.zeros(*ce.shape, 4))
            prev_state, prev_logits = state, logits

    device = device
    ce = {d: torch.cat(v, dim=0) for d, v in ce_by_depth.items()}
    feats = {d: torch.cat(v, dim=0) for d, v in feat_by_depth.items()}
    label = torch.full_like(ce[nmax], fill_value=float(nmax))
    decided = torch.zeros_like(ce[nmax], dtype=torch.bool)
    for d in range(1, nmax):
        gain = ce[d] - ce[d + 1]                     # >0 means the extra cycle helped
        stop_here = (gain < delta) & ~decided
        label[stop_here] = float(d)
        decided |= stop_here
        gain_all.append(gain)

    for d in range(1, nmax + 1):
        feats_all.append(feats[d])
        depth_all.append(torch.full_like(ce[d], float(d) / nmax))
        label_all.append((label == float(d)).to(ce[d].dtype))

    return {
        "feats": torch.cat(feats_all, dim=0),
        "depth_frac": torch.cat(depth_all, dim=0),
        "is_stop": torch.cat(label_all, dim=0),
        "label": label,
        "delta": delta,
        "nmax": nmax,
        "depth_hist": {d: int((label == float(d)).sum()) for d in range(1, nmax + 1)},
        "mean_gain": {d: float(g.mean()) for d, g in enumerate(gain_all, start=1)},
    }


def fit_head(data: dict, epochs: int = 200, lr: float = 1e-2, seed: int = 0) -> OracleHead:
    torch.manual_seed(seed)
    head = OracleHead()
    opt = torch.optim.Adam(head.parameters(), lr=lr)
    x, z, y = data["feats"], data["depth_frac"], data["is_stop"]
    pos_weight = torch.tensor([max(1.0, float((y == 0).sum()) / max(1.0, float(y.sum())))])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    for _ in range(epochs):
        logit = head(x, z)
        loss = loss_fn(logit, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred = (torch.sigmoid(head(x, z)) > 0.5).to(y.dtype)
        acc = float((pred == y).float().mean())
    head.eval()
    return head, {"bce": float(loss), "acc": acc, "pos_rate": float(y.mean())}


# --------------------------------------------------------------------------- #
class OracleGateStopper(Stopper):
    """Supervised halting: stop a position when the trained head says "done"."""

    controls = True
    learned = False          # no ST, no penalty: gradients never touch the trunk
    needs_ref = True

    def __init__(self, head: OracleHead, nmax: int = 4, min_cycles: int = 1,
                 threshold: float = 0.5):
        super().__init__(nmax, min_cycles)
        self.head = head
        self.threshold = threshold

    def parameters(self):
        return iter(())

    def observe_tokens(self, h: torch.Tensor, logits: torch.Tensor, cycle: int) -> torch.Tensor:
        prev_state, prev_logits = self._prev_state, self._prev_logits
        if prev_state is None or prev_state.shape[1] != h.shape[1]:
            feats = torch.zeros(*logits.shape[:-1], 4, dtype=h.dtype)
        else:
            feats = handcrafted_features(h, prev_state, logits, prev_logits)
        depth_frac = torch.full(logits.shape[:-1], float(cycle) / self.Nmax)
        with torch.no_grad():
            p = torch.sigmoid(self.head(feats, depth_frac))
        self._prev_state, self._prev_logits = h, logits
        stop = (p > self.threshold) & (cycle >= self.min_cycles)
        self._diag = {"p_stop": float(p.mean()), "p_stop_std": float(p.std()),
                      "stop_frac": float(stop.to(p.dtype).mean())}
        self.hard_path.append(bool(stop.all()))
        return stop


def save_head(head: OracleHead, stats: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": head.state_dict(), "stats": stats}, str(path))


def load_head(path: str | Path) -> tuple[OracleHead, dict]:
    ck = torch.load(str(path), map_location="cpu")
    head = OracleHead()
    head.load_state_dict(ck["state_dict"])
    head.eval()
    return head, ck.get("stats", {})
