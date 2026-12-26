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
REGIME = __import__("os").environ.get("PE_REGIME", "")
SUF = f"_{REGIME}" if REGIME else ""
JOURNAL = ROOT / "runs" / f"journal{SUF}.jsonl"
METRICS = ROOT / "runs" / f"metrics{SUF}.json"
INFLATION_TARGET = 2.5          # the "150% better" target: R=2.5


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
        "deltaL_for_target": abs(s) * math.log(INFLATION_TARGET),
    }


def _median(xs: list[float]) -> float:
    return float(np.median(xs)) if xs else float("nan")


# --------------------------------------------------------------------------- #
# Ladder-relative efficiency (the current headline metric)
#
# The reference is a *ladder*: one recipe trained at several widths, each rung
# measured on the same budget. The efficiency of an idea is then an
# iso-quality parameter ratio found by interpolating inside the ladder:
#
#     R_iso = P_eq(L_idea) / P_idea
#
# with no extrapolation. Ladders saturate (loss flattens), so a cumulative
# minimum is applied to the rungs; an idea better than every rung is reported
# as "above_ladder" with a lower bound P_eq >= P_max, never as a finite number.
# Project convention: efficiency % = (R_iso - 1) * 100, target 150% (= R 2.5).
# --------------------------------------------------------------------------- #
LADDERS = {
    "cnn": ROOT / "runs" / f"calibration_cnn{SUF}.json",             # plain CNN + aug3 + ema
    "convbest": ROOT / "runs" / f"calibration_convbest{SUF}.json",   # conv9 + aug3 + ema
    "conv9": ROOT / "runs" / f"calibration_conv9{SUF}.json",         # conv9, plain recipe
    "plain": ROOT / "runs" / f"calibration{SUF}.json",               # no conv at all
}
ALT_ARCH = ("mlp", "deepset", "cnn", "gru", "lstm")
LADDER_LABEL = {
    "cnn": "plain CNN + aug3 + ema",
    "convbest": "conv9+aug3+ema (transformer recipe)",
    "conv9": "conv9 (plain recipe)",
    "plain": "plain transformer",
}


def _load_ladder(path: Path) -> dict | None:
    if not path.exists():
        return None
    data = json.loads(path.read_text())
    pts = sorted(data.get("points", []), key=lambda p: p["P_core"])
    if len(pts) < 2:
        return None
    n_seeds = max(1, len(data.get("seeds", [])))
    P = [float(p["P_core"]) for p in pts]
    # medians: the seed distribution has collapses on this testbed, and the
    # idea side is judged on medians too, so both sides use the same statistic
    L = [float(p.get("loss_med", p["loss"])) for p in pts]
    # uncertainty of a *rung* is the standard error of its seed mean, not the
    # seed spread: the ladder point is an estimate, and its error is what
    # propagates into the interpolated parameter count
    # error of a median ~ 1.253 * sd / sqrt(n)
    S = [1.253 * float(p.get("loss_std", 0.0)) / math.sqrt(max(1, int(p.get("n_seeds", n_seeds))))
         for p in pts]
    Lc = list(np.minimum.accumulate(L))          # saturating ladders: enforce monotone
    return {"P": P, "L": Lc, "L_raw": L, "sd": S, "se": S, "seeds": data.get("seeds", [])}


def _p_equiv(L_idea: float, lad: dict) -> tuple[float | None, str]:
    P, L = lad["P"], lad["L"]
    if L_idea < L[-1]:
        return None, "above_ladder"        # beats the biggest rung: P_eq > P_max
    if L_idea > L[0]:
        return None, "below_ladder"        # worse than the smallest rung
    for i in range(len(P) - 1):
        if L[i] >= L_idea >= L[i + 1]:
            span = L[i] - L[i + 1]
            frac = 0.0 if span <= 1e-12 else (L[i] - L_idea) / span
            x = math.log(P[i]) + frac * (math.log(P[i + 1]) - math.log(P[i]))
            return float(math.exp(x)), "inside"
    return None, "below_ladder"


def _p_equiv_boot(L_idea: float, lad: dict, rng) -> float | None:
    """Parametric bootstrap: redraw each rung from N(L, sd) and the idea loss."""
    L = [l + (sd * rng.standard_normal() if sd > 0 else 0.0)
         for l, sd in zip(lad["L_raw"], lad["sd"])]
    lad_b = {"P": lad["P"], "L": list(np.minimum.accumulate(L)), "L_raw": L, "sd": lad["sd"]}
    pe, _ = _p_equiv(L_idea, lad_b)
    return pe


def build_metrics(journal: Path = JOURNAL, steps: int | None = None) -> dict:
    recs = [json.loads(l) for l in journal.read_text().splitlines() if l.strip()]
    if steps is not None:
        recs = [r for r in recs if r["budget"]["steps"] == steps]
    if not recs:
        return {"records": [], "fit": None}

    # ---- dedupe: keep the most recent record per idea (re-runs supersede) ---- #
    failed = [r for r in recs if r.get("error")]
    latest: dict[str, dict] = {}
    for r in recs:
        if r.get("error"):
            continue                   # a crashed run never supersedes a measured one
        latest[r["idea"]] = r          # journal is append-only => last wins
    recs = list(latest.values())

    # ---- calibration: the *current* reference family only ---- #
    # runs/calibration.json is rewritten by every `calibrate` call, so it always
    # matches the widths the metric is meant to use (journal keeps superseded ones).
    calib_file = ROOT / "runs" / f"calibration{SUF}.json"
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

    # ---- paired reference: same seeds => same init and same data order ----
    base_rec = next((r for r in recs if r["idea"] == "baseline"), None)
    base_by_seed = {}
    if base_rec:
        for run in base_rec["runs"]:
            base_by_seed[int(run["seed"])] = float(run["test_loss"])

    def paired_stats(runs: list[dict]) -> dict:
        """Mean paired difference vs baseline on the common seeds, plus a bootstrap CI."""
        pairs = [(base_by_seed[int(r["seed"])], float(r["test_loss"]))
                 for r in runs if int(r["seed"]) in base_by_seed]
        if len(pairs) < 2:
            return {}
        d = np.array([b - a for b, a in pairs])          # >0 => idea better
        rng = np.random.default_rng(0)
        boot = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        return {"n_pairs": len(pairs), "d_paired": float(d.mean()),
                "d_paired_ci": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
                "d_paired_std": float(d.std(ddof=1)) if len(d) > 1 else 0.0}

    out = []
    for r in failed:                    # keep failures visible, marked invalid
        out.append({**r, "decision": "invalid", "loss_med": None,
                    "flag": "failed", "P_core": None, "acc_med": None})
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
        # a model that beats every plain model in the calibration family is
        # outside the fitted law: R is not identifiable, report percentages only
        if med < fit["L_range"][0]:
            rec["flag"] = (rec["flag"] + " beyond_calibration").strip()
            rec["R_identifiable"] = False
        else:
            rec["R_identifiable"] = True

        ps = paired_stats(r["runs"]) if (r["idea"] != "baseline") else {}
        rec.update(ps)
        if ps:
            # parameter-adjusted surplus measured on the paired axis
            dP = fit["s"] * (math.log(r["P_core"]) - math.log(base_rec["P_core"]))
            rec["surplus_paired"] = float(ps["d_paired"] - dP)
            if abs(fit["s"]) > 0.02:
                rec["R_paired"] = float(math.exp(rec["surplus_paired"] / abs(fit["s"])))
                lo, hi = ps["d_paired_ci"]
                rec["R_paired_ci"] = [float(math.exp((lo - dP) / abs(fit["s"]))),
                                      float(math.exp((hi - dP) / abs(fit["s"])))]
        if base_med is not None:
            rec["delta_vs_base"] = float(base_med - med)
            rec["loss_improve_pct"] = float((base_med - med) / base_med * 100)
            base_acc = _median([x["test_acc"] for r0 in base for x in r0["runs"]]) if base else None
            rec["acc_improve_pp"] = float((rec["acc_med"] - base_acc) * 100) if base_acc else None
            # compute cost is reported as its own flag; it must not silently
            # cancel a parameter-efficiency win (parameter reuse is the whole
            # point of the track) - the reader weighs quality vs cost
            rec["cost_ok"] = (base_ce is None) or (r["CE_eff"] >= 0.8 * base_ce)
            rec["cost_flag"] = "" if rec["cost_ok"] else "costly"
            unstable = rec["loss_std_seed"] > 3 * noise
            if med > 2.0:                      # ~chance level: broken implementation
                rec["decision"] = "invalid"
                rec["flag"] = (rec["flag"] + " invalid").strip()
            elif r["idea"].startswith("calib_"):
                rec["decision"] = "calibration"
            elif r["idea"] == "baseline":
                rec["decision"] = "baseline"
            elif r.get("d_paired_ci"):
                lo_ci, hi_ci = r["d_paired_ci"]
                if lo_ci > 0:
                    rec["decision"] = "accepted"
                elif hi_ci < 0:
                    rec["decision"] = "rejected"
                else:
                    rec["decision"] = "within_noise"      # paired axis resolves it: no effect
            elif unstable and not r["idea"].startswith("calib_"):
                rec["decision"] = "unstable"
                rec["flag"] = (rec["flag"] + " unstable").strip()
            elif rec["surplus"] > noise and rec["R"]:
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

    # ---- ladder-relative efficiency ---- #
    ladders = {k: _load_ladder(v) for k, v in LADDERS.items()}
    ladder_pts = {k: ([] if lad is None else
                      [{"P": p, "L": l, "sd": sd, "se": se}
                       for p, l, sd, se in zip(lad["P"], lad["L_raw"], lad["sd"], lad["se"])])
                  for k, lad in ladders.items()}
    rng = np.random.default_rng(0)
    for rec in out:
        rec["R_iso"] = rec["R_iso_conv9"] = None
        rec["R_iso_plain"] = None
        rec["iso_status"] = ""
        rec["P_eq"] = None
        cfg = rec.get("cfg", {}) or {}
        arch = cfg.get("arch", "transformer")
        fam = arch if arch in ALT_ARCH else "convbest"
        rec["family"] = fam
        rec["ladder_used"] = fam if ladders.get(fam) is not None else "convbest"
        lad = ladders.get(rec["ladder_used"])
        if lad is None or rec.get("loss_med") is None:
            continue
        pe, status = _p_equiv(rec["loss_med"], lad)
        rec["iso_status"] = status
        rec["P_eq"] = pe
        if pe is not None:
            rec["R_iso"] = float(pe / rec["P_core"])
            draws = []
            seeds_l = [float(x["test_loss"]) for x in rec.get("runs", [])]
            for _ in range(400):
                li = _median(list(rng.choice(seeds_l, len(seeds_l)))) if seeds_l else rec["loss_med"]
                pb = _p_equiv_boot(li, lad, rng)
                if pb is not None:
                    draws.append(pb / rec["P_core"])
            if len(draws) >= 50:
                rec["R_iso_ci"] = [float(np.percentile(draws, 2.5)),
                                   float(np.percentile(draws, 97.5))]
        else:
            # lower bound: even the biggest rung is not enough
            rec["R_iso_lower_bound"] = float(lad["P"][-1] / rec["P_core"]) if status == "above_ladder" else None
        # cross-family reference: the same idea measured against the transformer
        # ladder (and, for transformer ideas, against the CNN ladder)
        alts = ("cnn", "convbest", "plain") if fam != "cnn" else ("convbest", "plain")
        for alt in alts:
            lb = ladders.get(alt)
            if lb is None:
                continue
            if alt == rec["ladder_used"]:
                continue
            pe2, st2 = _p_equiv(rec["loss_med"], lb)
            if pe2 is not None:
                rec["R_iso_" + alt] = float(pe2 / rec["P_core"])
            elif st2 == "above_ladder":
                rec["R_iso_" + alt] = float(lb["P"][-1] / rec["P_core"])   # lower bound
                rec["iso_status_" + alt] = "above_ladder"

    # A ratio alone would reward degenerate 1.3k-parameter models: the ladder is
    # steepest there, so a weak model still earns a big ratio. Only models that
    # clear a quality bar are ranked as candidates; the rest stay in the table.
    for r in out:
        r["eff_pct"] = (r["R_iso"] - 1) * 100 if r.get("R_iso") else None
        r["usable"] = bool(base_med and r.get("loss_med") is not None
                           and r["loss_med"] <= 0.75 * base_med)
    cand = [r for r in out if r.get("R_iso") and r.get("usable")
            and not r["idea"].startswith("calib_")]
    by_iso_all = sorted([r for r in out if r.get("R_iso") and not r["idea"].startswith("calib_")],
                        key=lambda r: -r["R_iso"])
    by_iso = sorted(cand, key=lambda r: -r["R_iso"]) or by_iso_all
    # cross-family: best loss reached by each architecture family and its price
    family_table = {}
    for r in out:
        if r["idea"].startswith("calib_"):
            continue
        f = r.get("family", "convbest")
        cur = family_table.get(f)
        if cur is None or r["loss_med"] < cur["loss"]:
            family_table[f] = {"idea": r["idea"], "loss": r["loss_med"],
                               "acc": r["acc_med"], "P": r["P_core"],
                               "R_vs_transformer": r.get("R_iso_convbest") if f != "convbest" else r.get("R_iso"),
                               "R_vs_transformer_status": r.get("iso_status_convbest", "")}
    ideas = [r for r in out if not r["idea"].startswith("calib_")]
    ideas.sort(key=lambda r: (r["loss_med"]))
    by_R = sorted([r for r in ideas if r.get("R_paired") or r.get("R")],
                  key=lambda r: -(r.get("R_paired") or r.get("R")))
    return {
        "fit": fit,
        "noise_floor": noise,
        "baseline_loss": base_med,
        "baseline_ce_eff": base_ce,
        "records": out,
        "best": by_R[0]["idea"] if by_R else (ideas[0]["idea"] if ideas else None),
        "best_loss_idea": (min(ideas, key=lambda r: r["loss_med"])["idea"] if ideas else None),
        "best_loss_pct": (min(ideas, key=lambda r: r["loss_med"]).get("loss_improve_pct") if ideas else None),
        "best_identifiable_R": next((r["R_paired"] for r in by_R
                                     if r.get("R_identifiable") and r.get("R_paired")), None),
        "best_identifiable_idea": next((r["idea"] for r in by_R
                                        if r.get("R_identifiable") and r.get("R_paired")), None),
        "best_R": (by_R[0].get("R_paired") or by_R[0].get("R")) if by_R else None,
        "target_R": INFLATION_TARGET,
        "families": family_table,
        "ladders": ladder_pts,
        "ladder_labels": LADDER_LABEL,
        "goal": {
            "target_pct": (INFLATION_TARGET - 1) * 100,
            "target_R": INFLATION_TARGET,
            "best_R_iso": by_iso[0]["R_iso"] if by_iso else None,
            "best_idea": by_iso[0]["idea"] if by_iso else None,
            "best_pct": (by_iso[0]["R_iso"] - 1) * 100 if by_iso else None,
            "best_ci": by_iso[0].get("R_iso_ci") if by_iso else None,
            "reached": bool(by_iso and by_iso[0]["R_iso"] >= INFLATION_TARGET),
            "best_loss_idea_of_that_model": by_iso[0].get("loss_med") if by_iso else None,
            "best_acc": by_iso[0].get("acc_med") if by_iso else None,
            "best_P": by_iso[0]["P_core"] if by_iso else None,
            "best_R_iso_any": by_iso_all[0]["R_iso"] if by_iso_all else None,
            "best_idea_any": by_iso_all[0]["idea"] if by_iso_all else None,
            "quality_bar": "loss <= 0.75 x plain baseline",
            "ladder": LADDER_LABEL["convbest"],
        },
        "n_ideas": len(ideas),
        "generated": time.time(),
    }


def main() -> None:
    steps = int(__import__("os").environ.get("PE_STEPS", 1500))
    m = build_metrics(steps=steps)
    METRICS.write_text(json.dumps(m, indent=2))
    fit = m.get("fit") or {}
    print(f"records {len(m['records'])} | slope {fit.get('s', 0):.4f} nat/lnP "
          f"R2 {fit.get('r2', 0):.3f} resid {fit.get('residual_std', 0):.4f} | "
          f"noise {m.get('noise_floor', 0):.4f} | ΔL для R={INFLATION_TARGET}: {fit.get('deltaL_for_target', 0):.4f}")
    for r in sorted(m["records"], key=lambda r: r["loss_med"]):
        R = f"{r['R']:.2f}" if r.get("R") else "  - "
        pp = f"{r['d_paired']:+.4f}" if r.get("d_paired") is not None else "   -   "
        ci = (f"[{r['d_paired_ci'][0]:+.4f},{r['d_paired_ci'][1]:+.4f}]"
              if r.get("d_paired_ci") else "")
        Rp = f"{r['R_paired']:.2f}" if r.get("R_paired") else " -  "
        print(f"  {r['idea']:14s} loss {r['loss_med']:.4f} P {r['P_core']:6d} "
              f"pairΔ {pp} {ci:20s} R_p {Rp} R {R} {r['decision']:12s} {r['flag']}")


if __name__ == "__main__":
    main()
