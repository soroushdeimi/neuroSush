"""Does the hierarchical TEM predict from memory? One seed and variant per run.

Scores novel-edge accuracy on three fresh sets of 4x4 worlds against the online
frequency baseline. ``--variant memory-off`` is the control: no fast-memory writes.

    python experiments/hierarchical_tem_check.py --seed 0 --variant full
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import replace

import torch

from neurosush.tem.hierarchical import HierarchicalTEMConfig, accuracy, train

BASE = HierarchicalTEMConfig(
    sensory=10,
    compressed=5,
    modules=(10, 10, 8),
    project=(4, 4, 3),
    hidden=20,
    batch=16,
    bptt=20,
    walk_len=200,
    widths=(4,),
    lr_max=3e-3,
    rate_ramp=200,
    decay_ramp=50,
    latent_ramp=200,
    correction_ramp=200,
)
VARIANTS = {
    "full": BASE,
    "memory-off": replace(BASE, memory_rate=0.0),
    "plain": replace(
        BASE, inference_memory_loss=False, calibrated_reductions=False, reliable_fusion=False
    ),
}


def main() -> None:
    """Train one seed and variant and print its scores as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="full")
    parser.add_argument("--updates", type=int, default=2000)
    args = parser.parse_args()
    torch.set_num_threads(1)
    config = VARIANTS[args.variant]
    started = time.monotonic()
    model, history = train(config, steps=args.updates * config.bptt, seed=args.seed)
    scores = [accuracy(model, config, steps=200, seed=s) for s in (987654, 111, 222)]
    print(
        json.dumps(
            {
                "variant": args.variant,
                "seed": args.seed,
                "updates": args.updates,
                "accuracy": sum(s["accuracy"] for s in scores) / len(scores),
                "frequency": sum(s["frequency"] for s in scores) / len(scores),
                "L_x_gen": sum(r["L_x_gen"] for r in history[-20:]) / 20,
                "seconds": round(time.monotonic() - started),
                "torch": torch.__version__,
            }
        )
    )


if __name__ == "__main__":
    main()
