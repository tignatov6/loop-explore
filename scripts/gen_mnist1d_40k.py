"""Generate a data-rich MNIST-1D split (variant A of the benchmark discussion).

The shipped mnist1d_data.pkl holds 4000 train / 1000 test examples, which is the
binding constraint on the parameter-efficiency testbed: seed spread (0.08-0.14 nat)
exceeds every architectural effect, and shift augmentation beats every block change.
The dataset is procedurally generated, so the fix is to draw more samples from the
same process, not to switch tasks.

Fidelity: with num_samples=5000 / seed=42 the generator must reproduce the shipped
file; the script asserts that before writing the 50k version.
"""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "param-efficiency" / "vendor"))

from mnist1d_gen.data import get_dataset_args, make_dataset  # noqa: E402


def build(n: int, seed: int = 42, train_split: float = 0.8) -> dict:
    args = get_dataset_args()
    args.num_samples, args.seed, args.train_split = n, seed, train_split
    return make_dataset(args)


def main() -> None:
    ref_path = ROOT / "param-efficiency" / "data" / "mnist1d_data.pkl"
    ref = pickle.load(open(ref_path, "rb"))

    check = build(5000)                      # must equal the shipped file
    same = (np.allclose(check["x"], ref["x"], atol=1e-6)
            and np.array_equal(check["y"], ref["y"])
            and np.allclose(check["x_test"], ref["x_test"], atol=1e-6))
    print(f"fidelity check vs shipped pkl: {'EXACT' if same else 'MISMATCH'}")
    if not same:
        print("  max |dx| =", float(np.abs(check["x"] - ref["x"]).max()))
        raise SystemExit("generator does not reproduce the shipped data; refusing to write")

    big = build(50000)
    out = ROOT / "param-efficiency" / "data" / "mnist1d_40k.pkl"
    payload = {
        "x": big["x"].astype(np.float32), "y": big["y"].astype(np.int64),
        "x_test": big["x_test"].astype(np.float32), "y_test": big["y_test"].astype(np.int64),
        "t": big["t"], "templates": big["templates"], "n_train": len(big["y"]),
    }
    with open(out, "wb") as f:
        pickle.dump(payload, f)
    print(f"wrote {out} ({out.stat().st_size/1e6:.1f} MB): "
          f"{payload['x'].shape[0]} train / {payload['x_test'].shape[0]} test")
    # quick sanity: class balance and that the 4k set is a subset in distribution
    print("train class counts:", np.bincount(payload["y"]))
    print("train mean/std:", float(payload["x"].mean()), float(payload["x"].std()))


if __name__ == "__main__":
    main()
