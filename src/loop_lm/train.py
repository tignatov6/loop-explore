"""Training / evaluation / generation benchmark for one experiment run."""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import torch

from .bpe import load_mixed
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


# --------------------------------------------------------------------------- #
def estimate_flops(cfg: dict, vocab_size: int, batch: int, ctx: int, cycles: float) -> dict:
    """Analytic training FLOPs per step (6PT for linear work, 4T^2d for attention).

    Counted per layer pass so looped configs are comparable with plain ones:
    a "pass" is one transformer block (attn 4d^2 + mlp 8d^2 = 12d^2 params).
    mlp_only's extra cycles run MLP only (8d^2), and no attention - that is
    exactly why its cost grows slower with ctx.
    """
    m, l = cfg["model"], cfg["loop"]
    dim = int(m["dim"])
    ratio = float(m.get("mlp_ratio", 4)) / 4.0
    n_layers = int(m["n_layers"])
    lt = l["type"]
    N = float(l.get("N", 1)) if lt != "base" else 1.0
    if cycles and cycles > 0:
        N = float(cycles)
    L = n_layers
    if lt == "base":
        full_passes, mlp_passes = L, 0.0
    elif lt in ("full_stack", "per_layer"):
        full_passes, mlp_passes = N * L, 0.0
    elif lt == "middle_block":
        pre = int(l.get("prelude_layers", 1))
        core = int(l.get("core_layers", 2))
        coda = int(l.get("coda_layers", 1))
        full_passes, mlp_passes = pre + N * core + coda, 0.0
    else:  # mlp_only: first cycle is a full pass over all layers
        full_passes, mlp_passes = float(L), max(0.0, N - 1.0) * L
    p_full = 12 * dim * dim * ratio          # params per full block
    p_mlp = 8 * dim * dim * ratio            # params of the MLP part only
    lin = full_passes * p_full + mlp_passes * p_mlp
    flops = 6.0 * batch * ctx * lin                       # fwd 2PT + bwd 4PT
    flops += 4.0 * batch * ctx * ctx * dim * full_passes  # attention score/matmul
    flops += 6.0 * batch * ctx * dim * vocab_size         # head (+ embedding grads)
    return {
        "flops_step": flops,
        "layer_passes": full_passes + mlp_passes,
        "full_passes": full_passes,
    }

def evaluate_val(
    model, stopper, val_ds, batch_size: int, diag_nmax: int | None = None,
    per_domain: dict | None = None, per_token: bool = False,
    last_only: bool = False,
) -> dict:
    """Validation loss / PPL, average depth, per-domain PPL and per-cycle diagnostics.

    per_token=True runs the deploy-style per-position early exit (each token gets
    its own depth); last_only=True makes the rule look only at the final position.
    """
    model.eval()
    controlled = stopper is not None and stopper.controls
    mode = "branch_token" if per_token else "branch"

    def _run(ds, keep_stats: bool = True):
        total_loss, total_tok = 0.0, 0
        cyc_num, cyc_den = 0.0, 0
        hist: dict[int, int] = {}
        cycle_stats: dict[int, dict] = {}
        with torch.no_grad():
            for xb, yb in ds.iter_batches(batch_size):
                if controlled:
                    logits, loss, info = model(
                        xb, yb, stopper=stopper, adaptive_mode=mode,
                        obs_last_only=last_only,
                    )
                else:
                    logits, loss, info = model(xb, yb)
                tok = xb.numel()
                total_loss += float(loss) * tok
                total_tok += tok
                cyc_num += info["cycles"] * tok
                cyc_den += tok
                if controlled:
                    if keep_stats:
                        _accumulate_cycle_stats(info["cycle_log"], info["cycles"], cycle_stats)
                    for k, v in (info.get("token_cycle_hist") or {}).items():
                        hist[int(k)] = hist.get(int(k), 0) + int(v)
        loss_avg = total_loss / max(1, total_tok)
        for st in cycle_stats.values():
            n = max(1, st["reached"])
            st["kl"] /= n
            st["p_stop"] /= n
            st["stab"] /= n
        return {
            "val_loss": loss_avg,
            "val_ppl": math.exp(loss_avg),
            "val_avg_cycles": cyc_num / max(1, cyc_den),
            "cycle_stats": cycle_stats,
            "cycle_hist": {str(k): v for k, v in sorted(hist.items())},
        }

    out = _run(val_ds)
    if controlled and per_token and out["cycle_hist"]:
        # depth << Nmax: report it, the deploy behaviour is now measurable
        hist = {int(k): v for k, v in out["cycle_hist"].items()}
        tot = sum(hist.values()) or 1
        out["frac_at_nmax"] = hist.get(stopper.Nmax, 0) / tot
    if per_domain:
        out["domain_ppl"] = {}
        for dom, ds in per_domain.items():
            r = _run(ds, keep_stats=False)
            out["domain_ppl"][dom] = r["val_ppl"]
            if controlled:
                out.setdefault("domain_cycles", {})[dom] = r["val_avg_cycles"]
    if diag_nmax is not None:
        diag_stop = ConvergenceStopper(nmax=diag_nmax, min_cycles=1, mode="kl", eps_kl=0.0)
        stats = out["cycle_stats"]
        with torch.no_grad():
            for xb, yb in val_ds.iter_batches(batch_size):
                _, _, info = model(
                    xb, yb, stopper=diag_stop, adaptive_mode="branch", obs_positions=obs_positions
                )
                _accumulate_cycle_stats(info["cycle_log"], info["cycles"], stats)
        for st in stats.values():
            n = max(1, st["reached"])
            st["kl"] /= n
            st["p_stop"] /= n
            st["stab"] /= n
        out["cycle_stats"] = stats
    return out


def quick_eval(model, stopper, ds, batch_size: int, n_batches: int = 8) -> dict:
    """Cheap fixed-window validation used for the in-training curves."""
    was_training = model.training
    model.eval()
    tot, n = 0.0, 0
    cyc, cyc_n = 0.0, 0
    controlled = stopper is not None and stopper.controls
    with torch.no_grad():
        for i, (xb, yb) in enumerate(ds.iter_batches(batch_size)):
            if i >= n_batches:
                break
            if controlled:
                _, loss, info = model(xb, yb, stopper=stopper, adaptive_mode="branch_token",
                                      obs_last_only=True)
                cyc += info["cycles"] * xb.numel()
                cyc_n += xb.numel()
            else:
                _, loss, info = model(xb, yb)
            tot += float(loss) * xb.numel()
            n += xb.numel()
    if was_training:
        model.train()
    out = {"val_loss": tot / max(1, n)}
    out["val_ppl"] = math.exp(min(20.0, out["val_loss"]))
    if controlled:
        out["val_cycles"] = cyc / max(1, cyc_n)
    return out


def bench_observation(model, stopper, ctx: int, batch: int = 1, repeats: int = 3) -> dict:
    """Deploy-shape cost of one stopping check, in ms.

    Compare full-sequence observation (T positions) with the last-position-only
    rule used for autoregressive decoding - the difference is the O(T*V) waste
    the previous implementation paid on every cycle.
    """
    import statistics as _st

    x = torch.randn(batch, ctx, model.dim)
    stopper.reset()
    with torch.no_grad():
        h0, p0 = model._token_states(x)
    if getattr(stopper, "needs_ref", False):
        stopper.set_ref(h0.mean(dim=1), p0)

    def _obs(last_only: bool) -> float:
        times = []
        with torch.no_grad():
            for _ in range(repeats):
                t0 = time.perf_counter()
                h, p = model._token_states(x)
                if last_only:
                    stopper.observe_tokens(h[:, -1:], p[:, -1:], 1)
                else:
                    stopper.observe_tokens(h, p, 1)
                times.append((time.perf_counter() - t0) * 1e3)
        return _st.median(times)

    return {
        "obs_ms_full": _obs(False),
        "obs_ms_last": _obs(True),
    }


def benchmark_generation(
    model, stopper, tokenizer, block_size: int,
    n_tokens: int = 96, warmup: int = 16, seed: int = 7,
    prompt: str = "ROMEO:", encode=None, decode=None,
) -> dict:
    """Autoregressive decode, batch=1, no KV cache (full re-forward per token) -
    identical procedure for every config, so timings are comparable."""
    model.eval()
    controlled = stopper is not None and stopper.controls
    enc = encode or (lambda t: list(tokenizer.encode(t)))
    dec = decode or (lambda ids: tokenizer.decode(ids))
    ctx = list(enc(prompt))
    gen = torch.Generator().manual_seed(seed)
    times, cycles, texts = [], [], []
    with torch.no_grad():
        for i in range(warmup + n_tokens):
            x = torch.tensor(ctx[-block_size:], dtype=torch.long).unsqueeze(0)
            t0 = time.perf_counter()
            if controlled:
                # deploy semantics: the rule looks at the final position only
                logits, _, info = model(
                    x, stopper=stopper, adaptive_mode="branch_token", obs_last_only=True
                )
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
        "gen_text": dec(texts)[:300],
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
    bs = int(d["block_size"])
    tokenizer_kind = d.get("tokenizer", "char")
    per_domain_val: dict = {}
    if tokenizer_kind == "bpe":
        mixed = load_mixed(d["dir"], bs, seed=1234)
        train_ds, val_ds = mixed["train"], mixed["val_all"]
        per_domain_val = mixed["val"]
        vocab_size = int(mixed["meta"]["vocab_size"])
        tokenizer = None                      # decoding uses the BPE file directly
        val_tokens = None
    else:
        corpus = load_corpus(d["path"])
        vocab = load_or_build_vocab(corpus, d.get("vocab_path", "data/char_vocab.json"))
        tokenizer = CharTokenizer(vocab)
        train_text, val_text = split_train_val(corpus, float(d.get("val_frac", 0.05)))
        train_tokens = tokenizer.encode(train_text)
        val_tokens = tokenizer.encode(val_text)
        train_ds = BlockDataset(train_tokens, bs, seed=1234)   # same batch order everywhere
        val_ds = BlockDataset(val_tokens, bs, seed=1234)
        vocab_size = tokenizer.vocab_size

    # ---- model + stopper ----
    model = build_model(cfg, vocab_size)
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
    obs_positions = int(cfg.get("stopper", {}).get("obs_positions", 0) or 0) or None
    # stoppers trained by supervision (oracle_gate) only ever run per-token, so the
    # training loop must use the same rule as deployment
    train_mode = "branch_token" if cfg.get("stopper", {}).get("per_token_train") else "branch"

    ckpt_every = int(tr.get("ckpt_every", 0) or 0)
    resume_from = tr.get("resume_from")
    start_step = 0
    if resume_from and Path(str(resume_from)).exists():
        ck = torch.load(str(resume_from), map_location="cpu")
        model.load_state_dict(ck["model"])
        if stopper is not None and stopper.learned and "stopper" in ck:
            missing, unexpected = stopper.load_state_dict(ck["stopper"])
            if missing or unexpected:
                print(f"  stopper state: missing={missing} unexpected={unexpected}", flush=True)
        try:
            opt.load_state_dict(ck["opt"])
        except (ValueError, KeyError):
            print("  optimizer state not restored (shape mismatch) - fresh optimizer", flush=True)
        start_step = int(ck.get("step", 0))
        print(f"  resumed from {resume_from} at step {start_step}", flush=True)

    step_ms_ema, cycles_ema = None, None
    last_losses: list[float] = []
    last_steps_ms: list[float] = []
    train_t0 = time.perf_counter()

    model.train()
    for step in range(start_step, steps):
        lr = lr_schedule(step, steps, warmup_steps, float(tr["lr"]), float(tr.get("min_lr_frac", 0.1)))
        for g in opt.param_groups:
            g["lr"] = lr

        xb, yb = train_ds.sample(batch_size)
        t0 = time.perf_counter()

        pen = None
        if learned and step >= stop_warmup:
            # ST blend training of the stopper
            logits, loss, info = model(
                xb, yb, stopper=stopper, adaptive_mode="blend", obs_positions=obs_positions
            )
            pen = stopper.expected_cycles()
            if pen is not None:
                loss = loss + penalty_lambda * pen
        elif controlled and stopper.learned:
            # warmup: train the body on variable-length trajectories
            k = int(warmup_rng.integers(1, nmax + 1))
            logits, loss, info = model(xb, yb, n_cycles=k)
        elif controlled:
            # convergence: its criterion gives variable-length trajectories
            logits, loss, info = model(
                xb, yb, stopper=stopper, adaptive_mode=train_mode,
                obs_positions=obs_positions,
            )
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
        eval_every = int(tr.get("eval_every", 0) or 0)
        if eval_every and step > 0 and step % eval_every == 0 and step != start_step:
            q = quick_eval(model, stopper, val_ds, int(cfg["eval"].get("val_batch_size", 8)))
            append_jsonl(metrics_path, {"step": step, "eval": q})
            print(f"  [eval] step {step:5d} val_ppl {q['val_ppl']:.3f}"
                  + (f" cycles {q['val_cycles']:.2f}" if "val_cycles" in q else ""), flush=True)
            model.train()
        if ckpt_every and step > 0 and step % ckpt_every == 0:
            ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step}
            if stopper is not None and stopper.learned:
                ck["stopper"] = stopper.state_dict()
            torch.save(ck, out_dir / f"ckpt_{step:06d}.pt")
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
        model, stopper, val_ds, int(cfg["eval"].get("val_batch_size", 32)),
        diag_nmax=diag_nmax,
        per_domain=per_domain_val or None,
        per_token=controlled,
        last_only=controlled,
    )
    obs = bench_observation(model, stopper, bs) if controlled else {}
    if tokenizer_kind == "bpe":
        from .bpe import load_bpe
        _tok = load_bpe(Path(d["dir"]) / d.get("bpe_file", mixed["meta"]["tokenizer"]))
        enc = lambda t: list(_tok.encode(t).ids)          # noqa: E731
        dec = lambda ids: _tok.decode(list(ids))          # noqa: E731
    else:
        enc = dec = None
    gen = benchmark_generation(
        model, stopper, tokenizer, bs, encode=enc, decode=dec,
        n_tokens=int(cfg["eval"].get("gen_tokens", 96)),
        warmup=int(cfg["eval"].get("gen_warmup", 16)),
        seed=int(exp.get("seed", 42)) + 7,
        prompt=cfg["eval"].get("prompt", cfg.get("data", {}).get("prompt", "Once upon a time")),
    )

    train_loss_final = float(np.mean(last_losses[-100:]))
    step_ms_final = float(np.mean(last_steps_ms[-100:]))

    fl = estimate_flops(cfg, vocab_size, batch_size, bs, float(np.mean(val["val_avg_cycles"])))
    summary = {
        "name": exp.get("name", out_dir.name),
        "status": "ok",
        "seed": int(exp.get("seed", 42)),
        "steps": steps,
        "batch_size": batch_size,
        "flops_step": fl["flops_step"],
        "flops_trained": fl["flops_step"] * max(1, steps - start_step),
        "layer_passes": fl["layer_passes"],
        "domain_ppl": val.get("domain_ppl"),
        "val_cycle_hist": val.get("cycle_hist"),
        "val_frac_at_nmax": val.get("frac_at_nmax"),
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
        **obs,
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
