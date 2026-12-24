# Derived from Justus Knierim, Benchmark Instances for Multi-Agent Pickup and
# Delivery Problems in Intralogistic Systems, https://doi.org/10.5281/zenodo.20159708
# https://creativecommons.org/licenses/by/4.0/ converted graphs, sampled orders,
# rescaled releases, added incident sites and variable crossings.
from pathlib import Path
import json

FILES = {
    "Cross": "cross",
    "Open": "open",
    "M22": "matrix_small",
    "M33": "matrix_large",
    "Neck": "neck",
    "Rack": "rack",
}


def graph(name, doors=None):
    d = json.loads((Path("data/layouts") / (FILES[name] + ".json")).read_text())
    xy = d["xy"]
    pool = set(d["pool"])
    assert not pool.intersection(
        sum(d["od"], []) + sum([d["starts"][str(f)] for f in (10, 20, 30)], [])
    )
    edges = d["edges"]
    if doors is not None:
        cross = [
            (a, b) for a, b in edges if sorted([xy[a][0], xy[b][0]]) == [16.5, 17.5]
        ]
        ok = [(a, b) for a, b in cross if a in pool and b in pool]
        ok.sort(key=lambda p: abs(xy[p[0]][1] - 10.5))
        main = ok[0]
        other = sorted((p for p in ok if p != main), key=lambda p: xy[p[0]][1])
        assert len(other) >= 2
        keep = [main, other[0], other[-1]]
        if doors:
            edges = [
                e for e in edges if tuple(e) not in cross or tuple(e) in keep[:doors]
            ]
        d["main"] = main[0]
        d["other"] = sorted(pool - set(sum(map(list, cross), [])))
    adj = [[] for x in xy]
    for a, b in edges:
        adj[a].append(b)
        adj[b].append(a)
    q = [0]
    seen = {0}
    for a in q:
        for b in adj[a]:
            if b not in seen:
                seen.add(b)
                q.append(b)
    assert len(seen) == len(xy)
    return d, edges
