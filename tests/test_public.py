"""Public acceptance tests for sec19-crdt-convergence-size.

Every test rebuilds the merged state from a deterministic increment log,
serializes it, restores it and scores totals through the restored copy.
Functional checks run first; the two objectives are then asserted together:
the estimate quality and the serialized state size.
"""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import sec19_crdt_convergence_size as mod

QUALITY_MIN = 0.90
SIZE_MAX = 560
ACTIVE_TOTAL = 40


def make_workload(seed, counters=150, replicas=4, max_weight=6, delta_max=9, repeat=1,
                  queries=70, burst=0):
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
    for _ in range(burst):
        counter = rnd.randrange(counters)
        delta = rnd.randint(1, delta_max)
        samples.append((counter, rnd.randrange(replicas), delta))
        totals[counter] = totals.get(counter, 0) + delta
    rnd.shuffle(samples)
    active = sorted(counter for counter, total in totals.items() if total >= ACTIVE_TOTAL)
    assert active, "workload must contain active counters"
    qs = [rnd.choice(active) for _ in range(queries)]
    if repeat > 1:
        qs = qs + qs[:15]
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


def check_functional():
    probe = {
        "samples": [(0, 0, 120), (1, 0, 140), (2, 0, 20), (0, 1, 5)],
        "queries": [0, 1, 9],
        "truth": [125, 140, 0],
    }
    model = mod.fit(probe["samples"])
    preds = mod.score(mod.deserialize(mod.serialize(model)), probe["queries"])
    check_preds(preds, probe)
    assert preds == probe["truth"], f"canonical totals wrong: {preds}"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_counter_estimates_baseline():
    check_functional()
    assert_balanced(3901)


def test_many_replicas_few_counters():
    check_functional()
    assert_balanced(3902, counters=140, replicas=7, delta_max=6)


def test_small_increments_many_counters():
    check_functional()
    assert_balanced(3903, counters=160, replicas=3, max_weight=7, delta_max=3)


def test_roundtrip_is_stable_and_deterministic():
    check_functional()
    workload = make_workload(3904, counters=150, replicas=5)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored state must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_late_burst_with_repeats():
    check_functional()
    assert_balanced(3905, counters=140, repeat=2, burst=400)