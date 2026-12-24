import csv
import numpy as np


def save(file, rows):
    with open(
        "output/statistics/" + file + ".csv", "w", newline="", encoding="utf8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)


names = [
    "Cross",
    "Open",
    "M22",
    "M33",
    "Neck",
    "Rack",
    "Open1",
    "Open2",
    "Open3",
    "Rack1",
    "Rack2",
    "Rack3",
]


def read(split, filename):
    with open(f"output/inputs/{split}.csv") as src:
        meta = list(csv.DictReader(src))
    ids = np.array([int(r["id"]) for r in meta if r["split"] == split])
    pos = {j: i for i, j in enumerate(ids)}
    a = {}
    with open(f"output/{filename}.csv") as f:
        lines = csv.reader(f)
        keys = next(lines)[3:]
        for block, method, seed, *y in lines:
            j = pos[int(block)]
            seed = int(seed)
            if method not in a:
                a[method] = np.full((5 if seed else 1, len(ids), len(y)), np.nan)
            k = seed - 101 if seed else 0
            assert np.isnan(a[method][k, j, 0])
            a[method][k, j] = y
    assert all(np.isfinite(z).all() for z in a.values())
    return ids, keys, a, meta
