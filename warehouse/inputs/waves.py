import csv
import hashlib
import itertools
import json
import random
from pathlib import Path
from .layouts import graph, FILES

offsets = {"train": 8000000, "event": 12000000, "comm": 13000000, "matched": 14000000}
names = list(FILES)


def make(index, split, h, doors):
    name = names[h]
    d, edges = graph(name, doors or None)
    layout_id = h if not doors else 6 + (h == 5) * 3 + doors - 1
    with open(f"output/inputs/{split}{layout_id}.in", "w") as f:

        def emit(*arg):
            print(*arg, file=f)

        emit(len(d["xy"]), len(edges))
        for a, b in edges:
            emit(a, b)
        for size in (10, 20, 30):
            emit(*d["starts"][str(size)])

        repeats = 1 if doors and split in ("event", "comm") else 2
        grid = itertools.product(
            (2, 4, 6), (10, 20, 30), [0, 1], [1, 2], range(repeats)
        )
        for j, (k, size, x, pace, _) in enumerate(grid):
            wave = offsets[split] + layout_id * 10000 + j
            rng = random.Random(
                wave - 10000 * (doors - 1) if split == "matched" else wave
            )
            jobs = d["od"].copy()
            rng.shuffle(jobs)
            rel = [max(0, t - d["release"]["1"][11]) * pace for t in d["release"]["1"]]
            assert sum(t == 0 for t in rel) == 12
            times = [0, 0] + [
                50 * (i - 1) + rng.randrange(-10, 11) for i in range(2, k)
            ]
            pool = d["other"].copy() if doors else d["pool"].copy()
            chosen = [d["main"]] if doors else []
            while len(chosen) < k:
                u = rng.choices(
                    pool, weights=[d["score"][a] if x else 1 for a in pool]
                )[0]
                pool.remove(u)
                chosen.append(u)
            emit(wave, k, size)
            faults = []
            for t, u in zip(times, chosen):
                r = rng.choice([30, 90, 180])
                c = round(r * rng.choice([0.15, 0.45, 0.8]))
                a = [
                    t,
                    u,
                    r,
                    c,
                    round(r * rng.uniform(0.7, 1.3)),
                    round(c * rng.uniform(0.7, 1.3)),
                ]
                faults.append(a)
                emit(*a)
            for (s, g), t in zip(jobs, rel):
                emit(s, g, t)
            index.append(
                dict(
                    id=wave,
                    split=split,
                    map=name,
                    env=layout_id,
                    doors=doors,
                    fleet=size,
                    k=k,
                    pace=pace,
                    stratum=["uniform", "exposure"][x],
                    orderHash=hashlib.sha256(
                        json.dumps([jobs, rel]).encode()
                    ).hexdigest(),
                    incidents=json.dumps(faults),
                )
            )


def generate():
    dest = Path("output/inputs")
    dest.mkdir(exist_ok=True, parents=True)
    hashes = set()
    for split in offsets:
        index = []
        if split != "matched":
            for h in range(6):
                make(index, split, h, 0)
        for h in [1, 5]:
            for doors in range(1, 3 if split == "train" else 4):
                make(index, split, h, doors)
        current = {r["orderHash"] for r in index}
        assert hashes.isdisjoint(current)
        hashes.update(current)
        if split == "matched":
            seen = {}
            for r in index:
                r["block"] = r["id"] - 10000 * (r["doors"] - 1)
                x = tuple(
                    r[k]
                    for k in ("orderHash", "incidents", "fleet", "pace", "k", "stratum")
                )
                assert x == seen.setdefault(r["block"], x)
            assert len(index) == 432 and len(current) == len(seen) == 144
        else:
            assert len(current) == len(index) == (720 if split == "train" else 648)
        with (dest / (split + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=index[0])
            w.writeheader()
            w.writerows(index)
