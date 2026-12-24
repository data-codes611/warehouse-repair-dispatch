import numpy as np
from .panels import read, save, names
from .bootstrap import stat


def calculate():
    ids, keys, a, _ = read("comm", "communication")
    assert len(a) == 5 and len(ids) == 648
    for v in a.values():
        assert np.max(abs(v[:, :, -1] - (v[:, :, 0] + v[:, :, 2]) / 2)) < 1.0e-8
    summ = []
    pairs = []
    seeds = []
    sub = []
    env = ids // 10000 % 100
    for pool, mask in [("core", env < 6), ("gate", env >= 6)]:
        bank = {k: v[:, mask] for k, v in a.items()}
        for k, v in bank.items():
            summ.append(
                dict(
                    pool=pool,
                    method=k,
                    **dict(zip(keys, v.mean((0, 1)))),
                    switchPct=100 * (v[:, :, 4] > 0).mean()
                )
            )
        for ref, method in [
            ("Plan", "Report"),
            ("Silent", "Report"),
            ("Silent", "Plan"),
            ("Silent", "Both"),
            ("Report", "Both"),
            ("Plan", "Both"),
        ] + [("Static", k) for k in ["Silent", "Report", "Plan", "Both"]]:
            for metric in ["cost", "flow", "p95", "tail", "repair"]:
                ix = keys.index(metric)
                d = bank[ref][:, :, ix] - bank[method][:, :, ix]
                z = d.mean(0)
                tag = dict(pool=pool, ref=ref, method=method, metric=metric)
                pairs.append(
                    dict(
                        **tag,
                        **stat(z, 6),
                        minSeed=d.mean(1).min(),
                        maxSeed=d.mean(1).max()
                    )
                )
                for j, g in enumerate(d.mean(1)):
                    seeds.append(dict(**tag, seed=j + 101, gain=g))
                if metric == "cost":
                    for h in np.unique(env[mask]):
                        sub.append(
                            dict(**tag, layout=names[h], **stat(z[env[mask] == h], 1))
                        )
    for name, tab in [
        ("channel_summary", summ),
        ("channel_pairs", pairs),
        ("channel_seeds", seeds),
        ("channel_sub", sub),
    ]:
        save(name, tab)
