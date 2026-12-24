"""Generate the Stage A config matrix + run order (YAML, one file per run)."""
from __future__ import annotations

from pathlib import Path

OUT = Path("configs/stageA")
ORDER = Path("configs/stageA_order.txt")
SEEDS = [42, 1234, 2024]

# (name, family, loop_over, stopper_over, steps, seeds)
MATRIX = [
    # ---- priority 1: anchors with a noise floor (3 seeds) ----
    ("a_base", "anchor", {}, None, 6000, SEEDS),
    ("a_base_long17", "anchor", {}, None, 10200, SEEDS),
    ("a_mlp_n2", "anchor", {"type": "mlp_only", "N": 2}, None, 6000, SEEDS),
    ("a_mid_n4", "anchor", {"type": "middle_block", "N": 4}, None, 6000, SEEDS),
    # ---- priority 1b: controls ----
    ("a_base_long25", "control", {}, None, 15000, [42]),
    ("a_full_n2", "control", {"type": "full_stack", "N": 2}, None, 6000, [42]),
    ("a_full_long", "control", {"type": "full_stack", "N": 2}, None, 18000, [42]),
    # ---- priority 2: other loops ----
    ("a_mlp_n4", "loop", {"type": "mlp_only", "N": 4}, None, 6000, [42]),
    ("a_mid_n2", "loop", {"type": "middle_block", "N": 2}, None, 6000, [42]),
    ("a_per_n2", "loop", {"type": "per_layer", "N": 2}, None, 6000, [42]),
    # ---- priority 1c/2: adaptive ----
    ("a_mid_conv", "adaptive", {"type": "middle_block", "N": 4},
     {"type": "convergence", "Nmax": 4, "min_cycles": 2, "mode": "or",
      "eps_kl": 0.15, "argmax_frac": 0.85, "obs_positions": 64}, 6000, [42]),
    ("a_mlp_conv", "adaptive", {"type": "mlp_only", "N": 4},
     {"type": "convergence", "Nmax": 4, "min_cycles": 2, "mode": "or",
      "eps_kl": 0.20, "argmax_frac": 0.85, "obs_positions": 64}, 6000, [42]),
    ("a_mid_manual", "adaptive", {"type": "middle_block", "N": 4},
     {"type": "conv_manual", "Nmax": 4, "min_cycles": 2, "penalty_lambda": 0.003,
      "obs_positions": 64}, 6000, [42]),
    ("a_mid_gate", "adaptive", {"type": "middle_block", "N": 4},
     {"type": "learned_gate", "Nmax": 4, "min_cycles": 2, "penalty_lambda": 0.003,
      "obs_positions": 64}, 6000, [42]),
]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    order = []
    for name, family, loop, stopper, steps, seeds in MATRIX:
        for seed in seeds:
            cfg_name = name if len(seeds) == 1 else f"{name}_s{seed}"
            lines = ["extends: ../stage_a_base.yaml", "experiment:", f"  name: {cfg_name}",
                     f"  family: {family}", f"  seed: {seed}"]
            if steps != 6000:
                lines += ["train:", f"  steps: {steps}"]
            if loop:
                lines += ["loop:"] + [f"  {k}: {v}" for k, v in loop.items()]
            if stopper:
                lines += ["stopper:"] + [f"  {k}: {v}" for k, v in stopper.items()]
            (OUT / f"{cfg_name}.yaml").write_text("\n".join(lines) + "\n")
            order.append(f"configs/stageA/{cfg_name}.yaml")
    ORDER.write_text("\n".join(order) + "\n")
    print(f"wrote {len(order)} configs -> {OUT}, order -> {ORDER}")


if __name__ == "__main__":
    main()
