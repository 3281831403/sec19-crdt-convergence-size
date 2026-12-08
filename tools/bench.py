"""Deterministic benchmark for sec19-crdt-convergence-size.

Runs one increment workload at the chosen data scale, prints the estimate
quality and the merged state size, and compares both with the thresholds.
"""

import argparse
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_crdt_convergence_size as mod

QUALITY_MIN = 0.90
SIZE_MAX = 560
ACTIVE_TOTAL = 40

SCENES = {
    "small": {"counters": 24, "max_weight": 6},
    "large": {"counters": 150, "max_weight": 6},
}


def make_workload(seed, counters=150, replicas=4, max_weight=6, delta_max=9, queries=70):
    rnd = random.Random(seed)
    samples = []
    totals = {}
    for counter in range(counters):
        weight = rnd.randint(1, max_weight)
        for _ in range(weight * weight):
            replica = rnd.randrange(replicas)
            delta = rnd.randint(1, delta_max)
            samples.append((counter, replica, delta))
            totals[counter] = totals.get(counter, 0) + delta
    rnd.shuffle(samples)
    active = sorted(counter for counter, total in totals.items() if total >= ACTIVE_TOTAL)
    if not active:
        active = [0]
    qs = [rnd.choice(active) for _ in range(queries)]
    truth = [totals[counter] for counter in qs]
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    total = 0.0
    for pred, want in zip(preds, truth):
        error = abs(float(pred) - float(want))
        total += 1.0 - min(1.0, error / max(1.0, float(want)))
    return total / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    for value in preds:
        assert isinstance(value, int) and value >= 0, "total must be a non negative integer"


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())