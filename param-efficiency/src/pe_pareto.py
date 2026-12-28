"""Selection rule for a local CPU model: what is actually best under a budget.

Reads runs/metrics_<regime>.json + runs/latency.json, prints
  * the Pareto front in (loss, P_core) and in (loss, flops/sequence),
  * the best model under a few concrete budgets.
Calibration ladders are excluded - they are reference points, not candidates.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

PARAM_BUDGETS = [4_000, 10_000, 25_000]
FLOP_BUDGETS = [1.0e8, 2.5e8, 5.0e8]


def load(reg: str) -> list[dict]:
    fn = {"4k": "metrics.json", "40k": "metrics_40k.json"}[reg]
    m = json.loads((ROOT / "runs" / fn).read_text())
    return [r for r in m["records"] if not r["idea"].startswith("calib_")
            and r.get("loss_med") is not None and r.get("P_core")]


def front(rows: list[dict], key: str) -> list[dict]:
    out = []
    for r in sorted(rows, key=lambda r: r[key]):
        if not out or r["loss_med"] < out[-1]["loss_med"] - 1e-9:
            out.append(r)
    return out


def main() -> None:
    lat = {}
    lp = ROOT / "runs" / "latency.json"
    if lp.exists():
        for r in json.loads(lp.read_text()):
            if "error" not in r:
                lat[(r["regime"], r["idea"])] = r["ms_b1"]
    report = {}
    for reg in ("4k", "40k"):
        rows = load(reg)
        print(f"\n=== {reg}: {len(rows)} candidates ===")
        for key, label in (("P_core", "parameters"), ("flops_step", "flops/sequence")):
            fr = front(rows, key)
            print(f"\nPareto front in loss vs {label}:")
            for r in fr:
                ms = lat.get((reg, r["idea"]))
                print(f"  {r['idea']:<20} loss {r['loss_med']:.3f}  {label} "
                      f"{r[key]:>10.0f}" if key == "P_core" else
                      f"  {r['idea']:<20} loss {r['loss_med']:.3f}  {label} {r[key]:.2e}")
                _ = ms
            report[f"{reg}_{key}"] = [{"idea": r["idea"], "loss": r["loss_med"],
                                       "value": r[key]} for r in fr]
        print("\nBest under budget:")
        picks = []
        for b in PARAM_BUDGETS:
            cand = [r for r in rows if r["P_core"] <= b]
            if cand:
                best = min(cand, key=lambda r: r["loss_med"])
                ms = lat.get((reg, best["idea"]))
                picks.append({"kind": "params", "budget": b, "idea": best["idea"],
                              "loss": best["loss_med"], "P_core": best["P_core"],
                              "flops": best.get("flops_step"), "ms_b1": ms})
        for b in FLOP_BUDGETS:
            cand = [r for r in rows if (r.get("flops_step") or 9e18) <= b]
            if cand:
                best = min(cand, key=lambda r: r["loss_med"])
                ms = lat.get((reg, best["idea"]))
                picks.append({"kind": "flops", "budget": b, "idea": best["idea"],
                              "loss": best["loss_med"], "P_core": best["P_core"],
                              "flops": best.get("flops_step"), "ms_b1": ms})
        for p in picks:
            ms = f"{p['ms_b1']:.2f} ms" if p.get("ms_b1") else "-"
            print(f"  {p['kind']:<7} <= {p['budget']:<10.0f} -> {p['idea']:<20} "
                  f"loss {p['loss']:.3f}  P {p['P_core']:<6} flops {p['flops']:.2e}  b1 {ms}")
        report[f"{reg}_picks"] = picks
    (ROOT / "runs" / "pareto.json").write_text(json.dumps(report, indent=1))
    print("\nwrote runs/pareto.json")


if __name__ == "__main__":
    main()
