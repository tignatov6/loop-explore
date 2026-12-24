"""Turn the journal into the calibrated parameter-efficiency metric.

Why not a global power law: on this testbed the loss is monotone only between
d8 and d24 (~1.6k..14k core params); from d32 on the curve is flat and d96
overfits (train 0.65 vs test 1.27). Fitting a global law over all widths, or
inverting one, is fiction. So the reference is a *local* log-linear fit

    L(P) = b + s * ln P          (fitted on the monotone calibration segment)

and an idea's surplus over that curve is converted into an equivalent parameter
ratio with the local slope:

    R = exp( (L_fit(P_idea) - L_idea) / |s| )

R = 1.8 means: a plain model would need 1.8x more parameters for the same loss.
Statistics are medians over seeds (the seed distribution has outliers), and any
idea whose parameter count falls outside the calibrated range is flagged.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "runs" / "journal.jsonl"
INFLATION_TARGET = 1.8          # the "80% better" target: R=1.8


def _fit_local(P: np.ndarray, L: np.ndarray) -> dict:
    """Least-squares L = b + s*ln P."""
    x = np.log(P)
    A = np.stack([x, np.ones_like(x)], axis=1)
    coef, *_ = np.linalg.lstsq(A, L, rcond=None)
    s, b = float(coef[0]), float(coef[1])
    pred = A @ coef
    sse = float(((L - pred) ** 2).sum())
    ss_tot = float(((L - L.mean()) ** 2).sum())
    return {
        "s": s, "b": b,
        "r2": float(1 - sse / max(1e-12, ss_tot)),
        "residual_std": math.sqrt(sse / max(1, len(L) - 2)),
        "P_range": [float(P.min()), float(P.max())],
        "L_range": [float(L.min()), float(L.max())],
        "points": [{"P": float(p), "L": float(l)} for p, l in zip(P, L)],
        "deltaL_for_80pct": abs(s) * math.log(INFLATION_TARGET),
    }


def _median(xs: list[float]) -> float:
    return float(np.median(xs)) if xs else float("nan")


def build_metrics(journal: Path = JOURNAL, steps: int | None = None) -> dict:
    recs = [json.loads(l) for l in journal.read_text().splitlines() if l.strip()]
    if steps is not None:
        recs = [r for r in recs if r["budget"]["steps"] == steps]
    if not recs:
        return {"records": [], "fit": None}

    # ---- dedupe: keep the most recent record per idea (re-runs supersede) ---- #
    latest: dict[str, dict] = {}
    for r in recs:
        latest[r["idea"]] = r          # journal is append-only => last wins
    recs = list(latest.values())

    # ---- calibration: the *current* reference family only ---- #
    # runs/calibration.json is rewritten by every `calibrate` call, so it always
    # matches the widths the metric is meant to use (journal keeps superseded ones).
    calib_file = ROOT / "runs" / "calibration.json"
    per_w: dict[int, list[float]] = {}
    if calib_file.exists():
        data = json.loads(calib_file.read_text())
        calib_std = {}
        for p in data.get("points", []):
            per_w[int(p["P_core"])] = [p["loss"]]
            calib_std[int(p["P_core"])] = float(p.get("loss_std", 0.0))
    if len(per_w) >= 2:
        P = np.array(sorted(per_w), dtype=float)
        L = np.array([_median(per_w[int(p)]) for p in P], dtype=float)
    else:
        return {"records": recs, "fit": None}
    fit = _fit_local(P, L)

    # ---- noise floor: seed spread of the reference size ---- #
    # noise floor: seed spread at the *reference* size (the comparison base),
    # not the max over widths - the smallest widths have outlier seeds that would
    # otherwise swamp every decision
    ref_w = max(per_w) if per_w else None
    noise = max(calib_std.get(ref_w, 0.0) if ref_w else 0.0, 0.005)

    base = [r for r in recs if r["idea"] == "baseline"]
    if not base:
        base = [r for r in recs if r["idea"] == f"calib_d24"]
    base_med = _median([x["test_loss"] for r in base for x in r["runs"]]) if base else None
    base_ce = float(np.mean([r["CE_eff"] for r in base])) if base else None

    out = []
    for r in recs:
        losses = [x["test_loss"] for x in r["runs"]]
        med = _median(losses)
        accs = [x["test_acc"] for x in r["runs"]]
        rec = dict(r)
        rec["loss_med"] = med
        rec["loss_std_seed"] = float(np.std(losses, ddof=1)) if len(losses) > 1 else 0.0
        rec["acc_med"] = _median(accs)
        rec["P_eff"] = None
        rec["R"] = None
        rec["surplus"] = None
        rec["flag"] = ""

        L_fit = fit["b"] + fit["s"] * math.log(r["P_core"])
        surplus = L_fit - med                    # >0 => idea beats the plain curve
        rec["L_fit"] = float(L_fit)
        rec["surplus"] = float(surplus)
        if abs(fit["s"]) > 0.02:
            rec["R"] = float(math.exp(surplus / abs(fit["s"])))
            rec["R_ci"] = [float(math.exp((surplus - noise) / abs(fit["s"]))),
                           float(math.exp((surplus + noise) / abs(fit["s"])))]
        else:
            rec["flag"] = "flat_slope"
        if not (fit["P_range"][0] * 0.98 <= r["P_core"] <= fit["P_range"][1] * 1.02):
            rec["flag"] = (rec["flag"] + " extrapolated").strip()

        if base_med is not None:
            rec["delta_vs_base"] = float(base_med - med)
            ce_ok = (base_ce is None) or (r["CE_eff"] >= 0.8 * base_ce)
            unstable = rec["loss_std_seed"] > 3 * noise
            if med > 2.0:                      # ~chance level: broken implementation
                rec["decision"] = "invalid"
                rec["flag"] = (rec["flag"] + " invalid").strip()
            elif r["idea"].startswith("calib_"):
                rec["decision"] = "calibration"
            elif r["idea"] == "baseline":
                rec["decision"] = "baseline"
            elif unstable and not r["idea"].startswith("calib_"):
                rec["decision"] = "unstable"
                rec["flag"] = (rec["flag"] + " unstable").strip()
            elif rec["surplus"] > noise and ce_ok and rec["R"]:
                rec["decision"] = "accepted"
            elif rec["surplus"] > noise and not ce_ok:
                rec["decision"] = "rejected_cost"
            elif rec["surplus"] < -noise:
                rec["decision"] = "rejected"
            else:
                rec["decision"] = "within_noise"
        else:
            rec["delta_vs_base"] = 0.0
            rec["decision"] = ""
        out.append(rec)

    ideas = [r for r in out if not r["idea"].startswith("calib_")]
    ideas.sort(key=lambda r: (r["loss_med"]))
    by_R = sorted([r for r in ideas if r.get("R")], key=lambda r: -r["R"])
    return {
        "fit": fit,
        "noise_floor": noise,
        "baseline_loss": base_med,
        "baseline_ce_eff": base_ce,
        "records": out,
        "best": by_R[0]["idea"] if by_R else (ideas[0]["idea"] if ideas else None),
        "best_R": by_R[0]["R"] if by_R else None,
        "target_R": INFLATION_TARGET,
        "n_ideas": len(ideas),
        "generated": time.time(),
    }


def main() -> None:
    steps = int(__import__("os").environ.get("PE_STEPS", 1500))
    m = build_metrics(steps=steps)
    (ROOT / "runs" / "metrics.json").write_text(json.dumps(m, indent=2))
    fit = m.get("fit") or {}
    print(f"records {len(m['records'])} | slope {fit.get('s', 0):.4f} nat/lnP "
          f"R2 {fit.get('r2', 0):.3f} resid {fit.get('residual_std', 0):.4f} | "
          f"noise {m.get('noise_floor', 0):.4f} | ΔL для R=1.8: {fit.get('deltaL_for_80pct', 0):.4f}")
    for r in sorted(m["records"], key=lambda r: r["loss_med"]):
        R = f"{r['R']:.2f}" if r.get("R") else "  - "
        print(f"  {r['idea']:14s} loss {r['loss_med']:.4f} (σ {r['loss_std_seed']:.4f}) "
              f"P {r['P_core']:6d} R {R} surplus {r['surplus']:+.4f} {r['decision']:12s} {r['flag']}")


if __name__ == "__main__":
    main()
