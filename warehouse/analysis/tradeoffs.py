import numpy as np
from .panels import read, save
from .bootstrap import stat, boot


def calculate():
    ids, keys, a, meta = read("matched", "crossings")
    assert len(a) == 6 and len(ids) == 432
    assert [int(r["block"]) for r in meta] == [
        14000000 + 10000 * h + j for h in (6, 9) for d in (1, 2, 3) for j in range(72)
    ]
    rows = []
    summary = []
    seeds = []
    for method, x in a.items():
        assert np.max(abs(x[:, :, -1] - (x[:, :, 0] + x[:, :, 2]) / 2)) < 1.0e-8
        for d in [1, 2, 3]:
            y = x.reshape(len(x), 2, 3, 72, -1)[:, :, d - 1]
            r = dict(zip(keys, y.mean((0, 1, 2))))
            del r["firstCrew"]
            summary.append(
                dict(
                    method=method,
                    doors=d,
                    **r,
                    towFirstPct=100 * ((y[:, :, :, 5].astype(int) & 2) > 0).mean(),
                )
            )
    for ref, method in [
        ("Plan", "Report"),
        ("Silent", "Report"),
        ("Silent", "Both"),
        ("F11", "F41"),
        ("F41", "Report"),
        ("Report", "Both"),
    ]:
        for key in ["cost", "flow", "tail", "p95", "tows", "repair"]:
            x = (a[ref] - a[method])[:, :, keys.index(key)]
            x = x.reshape(len(x), 2, 3, 72)
            for design, sl in [
                ("All", slice(2)),
                ("Open", slice(1)),
                ("Rack", slice(1, 2)),
            ]:
                data = x[:, sl]
                for first, second in [(1, 0), (2, 0), (3, 0), (1, 2), (2, 3), (1, 3)]:
                    z = data[:, :, first - 1] - (
                        data[:, :, second - 1] if second else 0
                    )
                    s = z.mean((1, 2))
                    tag = dict(
                        ref=ref,
                        method=method,
                        design=design,
                        metric=key,
                        doors=str(first) if not second else f"{first}-{second}",
                    )
                    rows.append(
                        dict(
                            **tag,
                            **stat(z.mean(0).ravel(), z.shape[1]),
                            minSeed=s.min(),
                            maxSeed=s.max(),
                        )
                    )
                    for j, v in enumerate(s):
                        seeds.append(
                            dict(**tag, seed=j + 101 if len(s) > 1 else 0, gain=v)
                        )
    save("crossing_summary", summary)
    save("crossing_pairs", rows)
    save("crossing_seeds", seeds)
    g = a["F11"][0] - a["F41"][0]
    ds = g[:, -1].reshape(2, 3, 72)
    dr = -g[:, keys.index("repair")].reshape(2, 3, 72)
    c = ds[:, 0].ravel()
    r = dr[:, 0].ravel()
    assert np.all(g.reshape(2, 3, 72, -1)[:, 1:] == 0)
    assert np.all(a["F41"][0, :, keys.index("tows")].reshape(2, 3, 72)[:, 0] == 1)
    bootIdx = boot(2, 72)
    den = r[bootIdx].mean(1)
    assert r.mean() > 0 and np.all(den > 0)
    threshold = c.mean() / r.mean()
    lo, hi = np.percentile(c[bootIdx].mean(1) / den, [2.5, 97.5])
    save(
        "crossing_tradeoff",
        [
            dict(
                n=len(c),
                serviceSaved=c.mean(),
                repairDelay=r.mean(),
                threshold=threshold,
                lo=lo,
                hi=hi,
                serviceWins=(c > 0).sum(),
                serviceLosses=(c < 0).sum(),
                longer=(r > 0).sum(),
                longerAndSaves=((r > 0) & (c > 0)).sum(),
            )
        ],
    )
