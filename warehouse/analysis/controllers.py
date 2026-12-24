import numpy as np
from .panels import read, save, names
from .bootstrap import stat


def calculate():
    ids, keys, a, _ = read("event", "controllers")
    assert (
        len(a) == 14
        and len(ids) == 648
        and np.max(a["Event"][:, :, keys.index("calls")]) == 0
    )
    env = ids // 10000 % 100
    rows = []
    pairs = []
    sub = []
    seeds = []
    corners = []
    for pool, mask in [("core", env < 6), ("gate", env >= 6)]:
        tab = {k: v[:, mask] for k, v in a.items()}
        avg = {k: v.mean(0) for k, v in tab.items()}
        m = env[mask]
        for k, v in tab.items():
            r = dict(zip(keys, avg[k].mean(0)))
            gap = avg[k][:, -1] - avg["Event"][:, -1]
            rows.append(
                dict(
                    pool=pool,
                    method=k,
                    **r,
                    **stat(gap, 6),
                    shortPct=100 * r["short"] / r["fleet"],
                    ratioPct=100 * r["ratio"] / r["fleet"],
                    switching=100 * (v[:, :, 10] > 0).mean(),
                    medianUs=np.median(v[:, :, 17]),
                    pct=100 * gap.mean() / r["cost"]
                )
            )
            for key in ["flow", "p95", "tail", "cost", "repair"]:
                j = keys.index(key)
                x = tab[k][:, :, j] - tab["Event"][:, :, j]
                pairs.append(
                    dict(
                        pool=pool,
                        ref=k,
                        metric=key,
                        **stat(x.mean(0), 6),
                        minSeed=x.mean(1).min(),
                        maxSeed=x.mean(1).max()
                    )
                )
            for l in np.unique(m):
                sub.append(
                    dict(pool=pool, ref=k, layout=names[l], **stat(gap[m == l], 1))
                )
            if pool == "core":
                sub.append(
                    dict(
                        pool=pool,
                        ref=k,
                        layout="other4",
                        **stat(gap[~np.isin(m, [0, 4])], 4)
                    )
                )
            else:
                for l in range(3):
                    sub.append(
                        dict(
                            pool=pool,
                            ref=k,
                            layout="gate" + str(l + 1),
                            **stat(gap[m % 3 == l], 2)
                        )
                    )
            if len(v) == 5:
                for j, y in enumerate(v):
                    seeds.append(
                        dict(
                            pool=pool,
                            method=k,
                            seed=j + 101,
                            cost=y[:, -1].mean(),
                            flow=y[:, 0].mean(),
                            tail=y[:, -2].mean(),
                            p95=y[:, 1].mean(),
                            gain=(avg["Static"][:, -1] - y[:, -1]).mean(),
                            switching=(y[:, 10] > 0).mean(),
                        )
                    )
        diff = lambda k: avg["Static"][:, -1] - avg[k][:, -1]
        net = diff("Event")
        c = diff("SwapFleet")
        d = diff("SwapCrew")
        for label, gap in [
            ("Net", net),
            ("CrewOnly", c),
            ("FleetOnly", d),
            ("CrewShare", (c + net - d) * 0.5),
            ("FleetShare", (d + net - c) * 0.5),
            ("Interaction", net - c - d),
        ]:
            corners.append(dict(pool=pool, component=label, **stat(gap, 6)))
    for name, table in zip(
        [
            "controller_summary",
            "controller_pairs",
            "controller_seeds",
            "controller_sub",
            "controller_credit",
        ],
        [rows, pairs, seeds, sub, corners],
    ):
        save(name, table)
