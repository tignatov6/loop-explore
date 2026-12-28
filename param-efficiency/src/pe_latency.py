"""CPU cost of the winning models: latency (quiet-window protocol), memory, params.

Protocol (same as the main track): one thread, batch 1 and batch 32, 3 repeats of
200 forwards after 50 warm-up runs, median of the repeats. Peak RSS is the max of
the process, so it is an upper bound for the model itself.
"""
from __future__ import annotations

import json
import resource
import statistics
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from pe_model import build_model  # noqa: E402

SEQ, VOCAB = 40, 32
TOP_N = 8


def measure(model, bs: int, iters: int = 200, warm: int = 50, repeats: int = 3) -> float:
    x = torch.randint(0, VOCAB, (bs, SEQ))
    model.eval()
    with torch.no_grad():
        for _ in range(warm):
            model(x)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            for _ in range(iters):
                model(x)
            times.append((time.perf_counter() - t0) / iters * 1000)
    return statistics.median(times)


def main() -> None:
    torch.set_num_threads(1)
    rows = []
    for reg, fn in (("4k", "metrics.json"), ("40k", "metrics_40k.json")):
        m = json.loads((ROOT / "runs" / fn).read_text())
        pool = [r for r in m["records"] if not r["idea"].startswith("calib_")
                and r.get("loss_med") is not None and r.get("P_core")]
        best = sorted(pool, key=lambda r: r["loss_med"])[:TOP_N - 2]
        # always measured: the reuse champion and a reference CNN of the same order of size
        wanted = {"shp_h1", "cnn_d64"}
        pp = ROOT / "runs" / "pareto.json"
        if pp.exists():                      # every model the selection rule recommends
            for x in json.loads(pp.read_text()).get(f"{reg}_picks", []):
                wanted.add(x["idea"])
        extra = {r["idea"]: r for r in pool if r["idea"] in wanted}
        ideas = best + [r for k, r in extra.items() if r not in best]
        for r in ideas:
            cfg = {k: v for k, v in (r.get("cfg") or {}).items()
                   if not k.startswith("_") and k not in ("tag", "ema", "aug_shift", "family")}
            try:
                model = build_model(cfg, vocab=VOCAB, seq_len=SEQ)
            except Exception as exc:  # a config that cannot be rebuilt is reported, not hidden
                rows.append({"regime": reg, "idea": r["idea"], "error": str(exc)[:80]})
                continue
            pc = model.param_counts().get("P_core")
            rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            lat1 = measure(model, 1)
            lat32 = measure(model, 32)
            rows.append({"regime": reg, "idea": r["idea"], "loss": round(r["loss_med"], 4),
                         "acc": round(100 * r["acc_med"], 1) if r.get("acc_med") else None,
                         "P_core": pc, "R_iso": round(r["R_iso"], 2) if r.get("R_iso") else None,
                         "ms_b1": round(lat1, 3), "ms_b32": round(lat32, 3),
                         "us_per_token": round(lat32 / 32 / SEQ * 1000, 1),
                         "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0),
                         "rss_mb_before": round(rss0 / 1024, 0)})
    out = ROOT / "runs" / "latency.json"
    out.write_text(json.dumps(rows, indent=1))
    print(f"{'regime':<7}{'idea':<20}{'loss':>7}{'P_core':>8}{'ms b1':>8}{'ms b32':>8}{'us/tok':>8}")
    for r in rows:
        if "error" in r:
            print(f"{r['regime']:<7}{r['idea']:<20}  ERROR {r['error']}")
            continue
        print(f"{r['regime']:<7}{r['idea']:<20}{r['loss']:>7.3f}{r['P_core']:>8}"
              f"{r['ms_b1']:>8.2f}{r['ms_b32']:>8.2f}{r['us_per_token']:>8.2f}")
    print("wrote", out)


if __name__ == "__main__":
    main()
