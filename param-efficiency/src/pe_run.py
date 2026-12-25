"""Run one idea: fixed budget, N seeds, objective metrics, append to the journal."""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pe_model import TinyCls, build_model  # noqa: E402
from pe_task import Batches, load, unigram_entropy  # noqa: E402

# regime chosen by a sweep (see IDEAS.md): lr 3e-3 is unstable at this size
# (seed std 0.040), 3000 steps overfits the 3.4k train split (loss 1.44);
# lr 1e-3 / 1500 steps / batch 64 gives seed std 0.0045 in ~39 s per seed.
BUDGET = {"steps": 1500, "batch": 64, "lr": 1e-3, "warmup": 100, "wd": 0.05,
          "min_lr_frac": 0.1, "grad_clip": 1.0}


def lr_at(step: int, steps: int, base: float, warmup: int, min_frac: float) -> float:
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(1, steps - warmup)
    return base * (min_frac + (1 - min_frac) * 0.5 * (1 + math.cos(math.pi * t)))


@torch.no_grad()
def evaluate(model, task, split: str) -> dict:
    model.eval()
    tok, lab = task[0][split], task[1][split]
    tot_loss, n = 0.0, 0
    correct = 0
    for xb, yb in Batches(tok, lab, 250, seed=7).full():
        logits = model(xb)
        tot_loss += float(F.cross_entropy(logits, yb, reduction="sum"))
        correct += int((logits.argmax(-1) == yb).sum())
        n += len(yb)
    return {"loss": tot_loss / n, "acc": correct / n, "n": n}


def run_once(cfg: dict, seed: int, budget: dict | None = None) -> dict:
    b = {**BUDGET, **(budget or {})}
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok, lab, meta = load(seed=0)                     # same split for every idea
    task = (tok, lab)
    ema_decay = cfg.get("ema") or None
    model_cfg = {k: v for k, v in cfg.items()
                 if not k.startswith("_") and k not in ("tag", "ema", "aug_shift", "family")}
    model = build_model(model_cfg, vocab=meta["n_bins"], seq_len=meta["seq_len"])
    counts = model.param_counts()
    opt = torch.optim.AdamW(model.parameters(), lr=b["lr"], weight_decay=b["wd"], betas=(0.9, 0.95))
    gen = Batches(tok["train"], lab["train"], b["batch"], seed=1234 + seed)
    aug = int(cfg.get("aug_shift", 0) or 0)

    shadow = [p.detach().clone() for p in model.parameters()] if ema_decay else None
    t0 = time.perf_counter()
    model.train()
    for step, (xb, yb) in enumerate(gen.steps(b["steps"])):
        if aug:
            shift = torch.randint(-aug, aug + 1, (xb.shape[0],))
            idx = (torch.arange(xb.shape[1])[None, :] - shift[:, None]) % xb.shape[1]
            xb = torch.gather(xb, 1, idx)
        lr = lr_at(step, b["steps"], b["lr"], b["warmup"], b["min_lr_frac"])
        for g in opt.param_groups:
            g["lr"] = lr
        logits = model(xb)
        loss = F.cross_entropy(logits, yb, label_smoothing=0.0)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), b["grad_clip"])
        opt.step()
        if ema_decay:
            with torch.no_grad():
                for sh, prm in zip(shadow, model.parameters()):   # shadow <- live
                    sh.mul_(ema_decay).add_(prm, alpha=1.0 - ema_decay)
    wall = time.perf_counter() - t0
    if ema_decay:                       # evaluate the averaged weights
        live = [p.detach().clone() for p in model.parameters()]
        with torch.no_grad():
            for p_, s_ in zip(model.parameters(), shadow):
                p_.copy_(s_)
        ema_eval = True
    else:
        ema_eval = False

    out = {"seed": seed, "wall_s": wall, **counts,
           "flops_step": model.flops_step(b["batch"], meta["seq_len"]),
           "steps": b["steps"]}
    for split in ("val", "test"):
        r = evaluate(model, task, split)
        out[f"{split}_loss"] = r["loss"]
        out[f"{split}_acc"] = r["acc"]
    if ema_eval and len(live) == len(shadow):
        with torch.no_grad():
            for p_, l_ in zip(model.parameters(), live):
                p_.copy_(l_)
    out["H0"] = unigram_entropy(lab["train"], lab["test"])
    return out


def run_idea(name: str, cfg: dict, seeds: list[int], note: str = "", budget: dict | None = None,
             journal: Path | None = None) -> dict:
    res = [run_once(cfg, s, budget) for s in seeds]
    loss = np.array([r["test_loss"] for r in res])
    acc = np.array([r["test_acc"] for r in res])
    P_core = res[0]["P_core"]
    P_all = res[0]["P_all"]
    H0 = res[0]["H0"]
    U = H0 - float(loss.mean())
    rec = {
        "idea": name,
        "note": note,
        "cfg": cfg,
        "seeds": seeds,
        "budget": {**BUDGET, **(budget or {})},
        "P_core": P_core,
        "P_all": P_all,
        "test_loss_mean": float(loss.mean()),
        "test_loss_std": float(loss.std(ddof=1)) if len(loss) > 1 else 0.0,
        "test_loss_ci": bootstrap_ci(res, "test_loss"),
        "test_acc_mean": float(acc.mean()),
        "test_acc_std": float(acc.std(ddof=1)) if len(acc) > 1 else 0.0,
        "val_loss_mean": float(np.mean([r["val_loss"] for r in res])),
        "H0": H0,
        "U": U,
        "PE_raw": U / max(1, P_core) * 1e3,
        "flops_step": res[0]["flops_step"],
        "CE_eff": U / max(1.0, res[0]["flops_step"]) * 1e9,
        "wall_s_mean": float(np.mean([r["wall_s"] for r in res])),
        "runs": res,
        "ts": time.time(),
        "status": "measured",
        "decision": "",
        "tag": cfg.get("tag", ""),
        "family": cfg.get("family", "plain"),
    }
    if journal is not None:
        journal.parent.mkdir(parents=True, exist_ok=True)
        with journal.open("a") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return rec


def bootstrap_ci(runs: list[dict], key: str, n_boot: int = 400, seed: int = 0) -> list[float]:
    """CI over seeds x eval noise budget (per-run loss already averages 1000 examples,
    so this mostly reflects seed noise + the eval-set sampling scale)."""
    vals = np.array([r[key] for r in runs])
    if len(vals) == 1:
        return [float(vals[0]), float(vals[0])]
    rng = np.random.default_rng(seed)
    means = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n_boot)]
    return [float(np.percentile(means, 5)), float(np.percentile(means, 95))]


def summarise(rec: dict) -> str:
    return (f"{rec['idea']:28s} loss {rec['test_loss_mean']:.4f}±{rec['test_loss_std']:.4f} "
            f"acc {rec['test_acc_mean']*100:.1f}%  P_core {rec['P_core']:6d} "
            f"PE_raw {rec['PE_raw']:.3f}  {rec['wall_s_mean']:.1f}s")
