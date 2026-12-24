"""Training / evaluation / generation benchmark for one experiment run."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from .data import BlockDataset, CharTokenizer, load_corpus, load_or_build_vocab, split_train_val
from .model import LoopTransformer
from .stoppers import ConvergenceStopper, build_stopper
from .utils import append_jsonl, count_parameters, peak_rss_mb, save_yaml, set_seed


# --------------------------------------------------------------------------- #
def build_model(cfg: dict, vocab_size: int) -> LoopTransformer:
    m, l = cfg["model"], cfg["loop"]
    return LoopTransformer(
        vocab_size=vocab_size,
        dim=int(m["dim"]),
        n_layers=int(m["n_layers"]),
        n_heads=int(m["n_heads"]),
        mlp_ratio=int(m.get("mlp_ratio", 4)),
        block_size=int(cfg["data"]["block_size"]),
        tie_embeddings=bool(m.get("tie_embeddings", True)),
        loop_type=l["type"],
        n_cycles=int(l.get("N", 1)),
        prelude_layers=int(l.get("prelude_layers", 1)),
        core_layers=int(l.get("core_layers", 2)),
        coda_layers=int(l.get("coda_layers", 1)),
    )


def lr_schedule(step: int, total: int, warmup: int, base_lr: float, min_frac: float) -> float:
    min_lr = base_lr * min_frac
    if step < warmup:
        return base_lr * (step + 1) / max(1, warmup)
    p = (step - warmup) / max(1, total - warmup)
    p = min(1.0, p)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * p))


def make_optimizer(model, stopper, cfg_train: dict):
    decay, no_decay = [], []
    for p in model.parameters():
        (decay if p.dim() >= 2 else no_decay).append(p)
    if stopper is not None and stopper.learned:
        for p in stopper.parameters():
            (decay if p.dim() >= 2 else no_decay).append(p)
    wd = float(cfg_train.get("weight_decay", 0.01))
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": wd},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=float(cfg_train["lr"]),
        betas=tuple(cfg_train.get("betas", [0.9, 0.95])),
    )


# --------------------------------------------------------------------------- #
def _accumulate_cycle_stats(cycle_log, cycles: int, cycle_stats: dict) -> None:
    for i, diag in enumerate(cycle_log):
        st = cycle_stats.setdefault(
            i + 1, {"reached": 0, "stopped": 0, "kl": 0.0, "p_stop": 0.0, "stab": 0.0}
        )
        st["reached"] += 1
        if cycles == i + 1:
            st["stopped"] += 1
        st["kl"] += diag.get("kl", 0.0)
        st["p_stop"] += diag.get("p_stop", 0.0)
        st["stab"] += diag.get("argmax_stab", 0.0)


def evaluate_val(
    model, stopper, val_ds: BlockDataset, batch_size: int, diag_nmax: int | None = None
) -> dict:
    """diag_nmax: if set (fixed-N runs of middle_block/mlp_only), run an extra
    observation-only pass with a convergence stopper that can never fire
    (eps_kl=0) to record per-cycle KL / argmax-stability statistics."""
    model.eval()
    controlled = stopper is not None and stopper.controls
    total_loss, total_tok = 0.0, 0
    cyc_num, cyc_den = 0.0, 0
    cycle_stats: dict[int, dict] = {}
    with torch.no_grad():
        for xb, yb in val_ds.iter_batches(batch_size):
            if controlled:
                logits, loss, info = model(xb, yb, stopper=stopper, adaptive_mode="branch")
            else:
                logits, loss, info = model(xb, yb)
            tok = xb.numel()
            total_loss += float(loss) * tok
            total_tok += tok
            cyc_num += info["cycles"] * tok
            cyc_den += tok
            if controlled:
                _accumulate_cycle_stats(info["cycle_log"], info["cycles"], cycle_stats)

        if diag_nmax is not None:
            diag_stop = ConvergenceStopper(nmax=diag_nmax, min_cycles=1, mode="kl", eps_kl=0.0)
            for xb, yb in val_ds.iter_batches(batch_size):
                _, _, info = model(xb, yb, stopper=diag_stop, adaptive_mode="branch")
                _accumulate_cycle_stats(info["cycle_log"], info["cycles"], cycle_stats)

    val_loss = total_loss / max(1, total_tok)
    for st in cycle_stats.values():
        n = max(1, st["reached"])
        st["kl"] /= n
        st["p_stop"] /= n
        st["stab"] /= n
    return {
        "val_loss": val_loss,
        "val_ppl": math.exp(val_loss),
        "val_avg_cycles": cyc_num / max(1, cyc_den),
        "cycle_stats": cycle_stats,
    }


def benchmark_generation(
    model, stopper, tokenizer: CharTokenizer, block_size: int,
    n_tokens: int = 96, warmup: int = 16, seed: int = 7,
    prompt: str = "ROMEO:",
) -> dict:
    """Autoregressive decode, batch=1, no KV cache (full re-forward per token) -
    identical procedure for every config, so timings are comparable."""
    model.eval()
    controlled = stopper is not None and stopper.controls
    ctx = list(tokenizer.encode(prompt))
    gen = torch.Generator().manual_seed(seed)
    times, cycles, texts = [], [], []
    with torch.no_grad():
        for i in range(warmup + n_tokens):
            x = torch.tensor(ctx[-block_size:], dtype=torch.long).unsqueeze(0)
            t0 = time.perf_counter()
            if controlled:
                logits, _, info = model(x, stopper=stopper, adaptive_mode="branch")
            else:
                logits, _, info = model(x)
            dt = time.perf_counter() - t0
            probs = torch.softmax(logits[0, -1].float(), dim=-1)
            nxt = int(torch.multinomial(probs, 1, generator=gen))
            ctx.append(nxt)
            if i >= warmup:
                times.append(dt)
                cycles.append(info["cycles"])
                texts.append(nxt)
    hist: dict[int, int] = {}
    for c in cycles:
        hist[c] = hist.get(c, 0) + 1
    return {
        "inf_ms_per_token": 1000.0 * float(np.mean(times)),
        "inf_ms_std": 1000.0 * float(np.std(times)),
        "inf_avg_cycles": float(np.mean(cycles)),
        "inf_cycle_hist": {str(k): v for k, v in sorted(hist.items())},
        "gen_text": tokenizer.decode(texts)[:300],
    }


# --------------------------------------------------------------------------- #
def run_training(cfg: dict, out_dir: str | Path, log_every: int = 50) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_yaml(cfg, out_dir / "config.resolved.yaml")

    exp = cfg["experiment"]
    set_seed(int(exp.get("seed", 42)))
    torch.set_num_threads(int(exp.get("torch_threads", 2)))

    # ---- data (identical for every run) ----
    d = cfg["data"]
    corpus = load_corpus(d["path"])
    vocab = load_or_build_vocab(corpus, d.get("vocab_path", "data/char_vocab.json"))
    tokenizer = CharTokenizer(vocab)
    train_text, val_text = split_train_val(corpus, float(d.get("val_frac", 0.05)))
    train_tokens = tokenizer.encode(train_text)
    val_tokens = tokenizer.encode(val_text)
    bs = int(d["block_size"])
    train_ds = BlockDataset(train_tokens, bs, seed=1234)   # same batch order everywhere
    val_ds = BlockDataset(val_tokens, bs, seed=1234)

    # ---- model + stopper ----
    model = build_model(cfg, tokenizer.vocab_size)
    loop_cfg = cfg["loop"]
    stopper = None
    if loop_cfg["type"] in ("middle_block", "mlp_only"):
        scfg = dict(cfg.get("stopper", {"type": "fixed"}))
        if scfg.get("type") == "fixed":
            scfg["N"] = int(loop_cfg.get("N", 1))
        stopper = build_stopper(scfg, dim=int(cfg["model"]["dim"]))
    pm = count_parameters(model)
    ps = count_parameters(stopper) if (stopper is not None and stopper.learned) else {
        "params_total": 0, "params_trainable": 0
    }

    tr = cfg["train"]
    steps = int(tr["steps"])
    batch_size = int(tr["batch_size"])
    opt = make_optimizer(model, stopper, tr)
    grad_clip = float(tr.get("grad_clip", 1.0))
    warmup_steps = int(tr.get("warmup_steps", 150))
    stop_warmup = int(tr.get("stop_warmup_steps", 0))       # learned stoppers only
    penalty_lambda = float(cfg.get("stopper", {}).get("penalty_lambda", 0.01))
    nmax = int(cfg.get("stopper", {}).get("Nmax", 4))
    warmup_rng = np.random.default_rng(int(exp.get("seed", 42)) + 1)

    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    controlled = stopper is not None and stopper.controls
    learned = controlled and stopper.learned

    step_ms_ema, cycles_ema = None, None
    last_losses: list[float] = []
    last_steps_ms: list[float] = []
    train_t0 = time.perf_counter()

    model.train()
    for step in range(steps):
        lr = lr_schedule(step, steps, warmup_steps, float(tr["lr"]), float(tr.get("min_lr_frac", 0.1)))
        for g in opt.param_groups:
            g["lr"] = lr

        xb, yb = train_ds.sample(batch_size)
        t0 = time.perf_counter()

        pen = None
        if learned and step >= stop_warmup:
            # ST blend training of the stopper
            logits, loss, info = model(xb, yb, stopper=stopper, adaptive_mode="blend")
            pen = stopper.expected_cycles()
            if pen is not None:
                loss = loss + penalty_lambda * pen
        elif controlled and stopper.learned:
            # warmup: train the body on variable-length trajectories
            k = int(warmup_rng.integers(1, nmax + 1))
            logits, loss, info = model(xb, yb, n_cycles=k)
        elif controlled:
            # convergence: its criterion gives variable-length trajectories
            logits, loss, info = model(xb, yb, stopper=stopper, adaptive_mode="branch")
        else:
            logits, loss, info = model(xb, yb)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        if grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            if stopper is not None and stopper.learned:
                torch.nn.utils.clip_grad_norm_(stopper.parameters(), grad_clip)
        opt.step()

        dt = (time.perf_counter() - t0) * 1000.0
        step_ms_ema = dt if step_ms_ema is None else 0.95 * step_ms_ema + 0.05 * dt
        cyc = float(info["cycles"])
        cycles_ema = cyc if cycles_ema is None else 0.95 * cycles_ema + 0.05 * cyc
        ce = float(loss.detach()) - (penalty_lambda * float(pen) if pen is not None else 0.0)
        last_losses.append(ce)
        last_steps_ms.append(dt)
        if len(last_losses) > 200:
            last_losses.pop(0)
            last_steps_ms.pop(0)

        if step % log_every == 0 or step == steps - 1:
            append_jsonl(
                metrics_path,
                {
                    "step": step,
                    "loss": ce,
                    "ppl": math.exp(min(20.0, ce)),
                    "lr": lr,
                    "step_ms": dt,
                    "step_ms_ema": step_ms_ema,
                    "cycles_ema": cycles_ema,
                    "penalty": float(pen) if pen is not None else None,
                },
            )
        if step % 500 == 0:
            print(f"  step {step:5d}/{steps}  loss {ce:.4f}  ppl {math.exp(min(20, ce)):.3f}  "
                  f"{step_ms_ema:.1f} ms/step  cycles {cycles_ema:.2f}", flush=True)
        model.train()

    train_time_s = time.perf_counter() - train_t0

    # ---- evaluation ----
    diag_nmax = None
    if (
        cfg["eval"].get("collect_cycle_diagnostics")
        and loop_cfg["type"] in ("middle_block", "mlp_only")
        and not controlled
    ):
        diag_nmax = int(loop_cfg.get("N", 4))
    val = evaluate_val(
        model, stopper, val_ds, int(cfg["eval"].get("val_batch_size", 32)), diag_nmax=diag_nmax
    )
    gen = benchmark_generation(
        model, stopper, tokenizer, bs,
        n_tokens=int(cfg["eval"].get("gen_tokens", 96)),
        warmup=int(cfg["eval"].get("gen_warmup", 16)),
        seed=int(exp.get("seed", 42)) + 7,
        prompt=cfg["eval"].get("prompt", "ROMEO:"),
    )

    train_loss_final = float(np.mean(last_losses[-100:]))
    step_ms_final = float(np.mean(last_steps_ms[-100:]))

    summary = {
        "name": exp.get("name", out_dir.name),
        "status": "ok",
        "loop_type": loop_cfg["type"],
        "N": int(loop_cfg.get("N", 0)) or None,
        "Nmax": nmax if controlled else None,
        "stopper": cfg.get("stopper", {}).get("type", "none") if controlled else "fixed",
        "adaptive": bool(controlled),
        "params_model": pm["params_total"],
        "params_stopper": ps["params_total"],
        "params_total": pm["params_total"] + ps["params_total"],
        "train_loss_final": train_loss_final,
        "train_ppl_final": math.exp(min(20.0, train_loss_final)),
        "val_loss": val["val_loss"],
        "val_ppl": val["val_ppl"],
        "val_avg_cycles": val["val_avg_cycles"],
        "cycle_stats": {str(k): v for k, v in val["cycle_stats"].items()},
        "train_time_s": train_time_s,
        "step_ms": step_ms_final,
        "peak_rss_mb": peak_rss_mb(),
        **gen,
    }
    append_jsonl(out_dir / "summary.jsonl", summary)
    print(
        f"DONE {summary['name']}: val_ppl {summary['val_ppl']:.3f}  "
        f"train {train_time_s:.0f}s  {step_ms_final:.1f} ms/step  "
        f"inf {summary['inf_ms_per_token']:.1f} ms/tok  "
        f"cycles {summary['inf_avg_cycles']:.2f}  peak {summary['peak_rss_mb']:.0f} MB",
        flush=True,
    )
    return summary
