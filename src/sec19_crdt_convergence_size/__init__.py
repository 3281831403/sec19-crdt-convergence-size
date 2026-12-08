"""Convergent counter merge (initial implementation).

The state keeps a bounded window of counters, each with its merged total in a
packed slot. Small counter spaces fit inside the window and are merged exactly;
larger spaces leave most counters outside it.
"""

import struct

ACTIVE_TOTAL = 40
_CAPACITY = 64
_MAGIC = b"CR1"


def fit(samples):
    totals = {}
    order = []
    for counter, replica, delta in samples:
        counter = int(counter)
        if counter not in totals:
            if len(order) >= _CAPACITY:
                continue
            totals[counter] = 0
            order.append(counter)
        totals[counter] += int(delta)
    return {"active_total": ACTIVE_TOTAL, "counters": order,
            "totals": [totals[counter] for counter in order]}


def score(model, queries):
    table = dict(zip(model["counters"], model["totals"]))
    return [int(table.get(int(query), 0)) for query in queries]


def serialize(model):
    parts = [_MAGIC, struct.pack(">HH", int(model["active_total"]), len(model["counters"]))]
    for counter, total in zip(model["counters"], model["totals"]):
        parts.append(struct.pack(">BH", counter, total))
    return b"".join(parts)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported counter state format")
    active_total, count = struct.unpack(">HH", data[3:7])
    counters = []
    totals = []
    offset = 7
    for _ in range(count):
        counter, total = struct.unpack(">BH", data[offset:offset + 3])
        counters.append(counter)
        totals.append(total)
        offset += 3
    return {"active_total": active_total, "counters": counters, "totals": totals}