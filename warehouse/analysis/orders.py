import hashlib
from .outcomes import service
import json
from functools import lru_cache
from itertools import product
import numpy as np
from .metrics import D, read, meta, tag, ci, qv, comp, export


def calculate():
    ctrl = ["F11", "F41", "Silent", "Plan", "Report", "Both"]
    runs = read("crossings").merge(
        meta("matched"), on="id", sort=False, how="left", validate="many_to_one"
    )
    assert (
        len(runs) == 9504
        and runs.groupby("block").orderHash.nunique().max() == 1
        and runs.block.nunique() == 144
    )
    assert (
        runs.groupby("block").incidents.nunique().max() == 1
        and runs.orderHash.nunique() == 144
    )
    a = np.fromfile(D / "orders.bin", dtype="<i2").reshape(9504, 200, 3)
    lag = a[:, :, 0]
    service(runs, lag)
    pre = a[:, :, 1]
    wait = a[:, :, 2]
    move = lag - pre - wait
    assert move.min() > 0 and pre.min() >= 0 and wait.min() >= 0
    assert np.allclose(lag.mean(1), runs.flow) and np.array_equal(
        np.sort(lag)[:, 189], runs.p95
    )
    assert np.allclose(np.sort(lag)[:, 180:].mean(1), runs["tail"])

    @lru_cache(None)
    def pick(m, h, k):
        z = runs[
            (runs.method == m) & (runs["map"] == h) & (runs.doors == k)
        ].sort_values(["block", "seed"])
        assert len(z) == 72 * (1 if m.startswith("F") else 5)
        return z

    def policies(k):
        return ctrl if k == 1 else ["F11"] + ctrl[2:]

    def policy(k, m):
        return "F11 = F41" if k > 1 and m == "F11" else tag(m)

    maps = ["Open", "Rack"]
    for h in maps:
        for k in [2, 3]:
            assert np.array_equal(
                a[pick("F11", h, k).index], a[pick("F41", h, k).index]
            )
            for v in ["cost", "p95", "repair", "tows", "firstCrew"]:
                assert np.array_equal(
                    pick("F11", h, k)[v].values, pick("F41", h, k)[v].values
                )
    rows = []
    for h, k in product(maps, [1, 2]):
        for m in policies(k):
            b, c = [
                pick(m, h, x).groupby("block").mean(numeric_only=True)
                for x in [k, k + 1]
            ]
            assert len(b) == 72 and b.index.equals(c.index)
            d = b - c
            g = d.cost.values
            row = [h, f"{k}–{k+1}", policy(k, m)]
            rows.append(
                row
                + [
                    b.cost.mean(),
                    c.cost.mean(),
                    g.mean(),
                    100 * g.mean() / b.cost.mean(),
                    *ci(g),
                    d.flow.mean(),
                    d["tail"].mean(),
                    d.p95.mean(),
                    np.median(g),
                ]
            )

    export(
        "capacity",
        rows,
        [
            "Layout",
            "Gates",
            "Policy",
            "Mean service cost / Before",
            "Mean service cost / After",
            "Mean service cost / Saved",
            "Mean service cost / Saved %",
            "Paired 95% CI / Lower",
            "Paired 95% CI / Upper",
            "Time saved / Mean",
            "Time saved / Tail",
            "Time saved / P95",
            "Saving / Median",
        ],
    )
    rows = []
    rank = np.argsort(lag, kind="stable", axis=1)[:, -20:]
    for h, k in product(maps, [1, 2, 3]):
        for m in policies(k):
            idx = pick(m, h, k).index
            whole = np.array([x[idx].mean() for x in (pre, wait, move)])
            tail = np.array(
                [
                    np.take_along_axis(x[idx], rank[idx], axis=1).mean()
                    for x in (pre, wait, move)
                ]
            )
            assert np.isclose(whole.sum(), lag[idx].mean()) and np.isclose(
                tail.sum(), runs["tail"].iloc[idx].mean()
            )
            rows.append(
                [
                    h,
                    k,
                    policy(k, m),
                    *whole,
                    100 * whole[0] / whole.sum(),
                    *tail,
                    100 * tail[0] / tail.sum(),
                    100 * (tail[0] - whole[0]) / (tail.sum() - whole.sum()),
                    100 * (tail[1] - whole[1]) / (tail.sum() - whole.sum()),
                ]
            )

    export(
        "delay",
        rows,
        [
            "Layout",
            "Gates",
            "Policy",
            "All orders in steps / Queue",
            "All orders in steps / Wait",
            "All orders in steps / Travel",
            "All orders / Queue %",
            "Slowest 20 in steps / Queue",
            "Slowest 20 in steps / Wait",
            "Slowest 20 in steps / Travel",
            "Slowest 20 / Queue %",
            "Excess time / Queue %",
            "Excess time / Wait %",
        ],
    )
    rows = []
    for h, k in product(maps, [1, 2]):
        x = pick("Report", h, k)
        y = pick("Report", h, k + 1)
        assert x[["block", "seed", "orderHash"]].equals(
            y[["block", "seed", "orderHash"]].set_axis(x.index)
        )
        for f, p in product([10, 20, 30], [1, 2]):
            mask = ((x.fleet == f) & (x.pace == p)).values
            v, w = [lag[u.index[mask]].reshape(12, 5, 200).mean(1) for u in [x, y]]
            d = (v - w).round(6)
            plus, tie, minus = comp(d)
            assert plus + tie + minus == 2400
            wave = d.mean(1)
            adv = np.maximum(d, 0)
            key = [h, f"{k}–{k+1}", f, p]
            rows.append(
                key
                + [
                    v.mean(),
                    w.mean(),
                    d.mean(),
                    100 * d.mean() / v.mean(),
                    plus,
                    100 * plus / d.size,
                    np.median(d),
                    adv.sum() / 12,
                    d.sum() / 12,
                    wave.std(ddof=1),
                ]
            )

    export(
        "orders",
        rows,
        [
            "Layout",
            "Gates",
            "Robots",
            "Pace",
            "Mean flow time / Before",
            "Mean flow time / After",
            "Mean flow time / Saved",
            "Mean flow time / Saved %",
            "Faster orders / Orders",
            "Faster orders / Share %",
            "Paired / Median",
            "Steps per wave / Gross",
            "Steps per wave / Net",
            "Wave gain / SD",
        ],
    )

    def releases(h):
        a = np.fromstring(
            (D / "inputs" / f"matched{h}.in").read_text(), sep=" ", dtype=int
        )
        pos = 62 + 2 * a[1]
        r = {}
        for j in range(72):
            wave, n, f = a[pos : pos + 3]
            pos += 3 + 6 * n
            jobs = a[pos : pos + 600].reshape(200, 3)
            pos += 600
            assert wave == 14000000 + 10000 * h + j and np.all(np.diff(jobs[:, 2]) >= 0)
            test = json.dumps([jobs[:, :2].tolist(), jobs[:, 2].tolist()]).encode()
            assert (
                hashlib.sha256(test).hexdigest()
                == runs.loc[runs.id == wave, "orderHash"].iloc[0]
            )
            r[wave] = jobs[:, 2]
        assert pos == len(a)
        return r

    release = {k: v for t in range(6, 12) for k, v in releases(t).items()}
    rows = []
    for h, f, p, k in product(maps, [10, 20, 30], [1, 2], [1, 2, 3]):
        data = pick("Report", h, k)
        u = data[(data.fleet == f) & (data.pace == p)]
        r = np.stack([release[i] for i in u.id])
        assert len(u) == 60 and (r == r[0]).all()
        finish = np.sort(lag[u.index] + r, axis=1)
        pct = finish[:, [49, 99, 149, 179, 199]].reshape(12, 5, 5).mean(1)
        at = r[0, -1]
        opened = 200 - (finish <= at).sum(1)
        peaks = np.max(
            np.stack(
                [
                    np.arange(1, 201) - np.searchsorted(end, r[0], side="right")
                    for end in finish
                ]
            ),
            axis=1,
        )
        rows.append(
            [
                h,
                f,
                p,
                k,
                *pct.mean(0),
                qv(pct[:, 4], 90),
                (pct[:, 4] - pct[:, 3]).mean(),
                peaks.mean(),
                opened.mean(),
                (pct[:, 4] - at).mean(),
            ]
        )

    export(
        "milestones",
        rows,
        [
            "Layout",
            "Robots",
            "Pace",
            "Gates",
            "Mean completion step by order rank / 50",
            "Mean completion step by order rank / 100",
            "Mean completion step by order rank / 150",
            "Mean completion step by order rank / 180",
            "Mean completion step by order rank / 200",
            "Last order / P90",
            "Final 20 / Span",
            "Open orders / Peak",
            "Open orders / At close",
            "Runoff / Steps",
        ],
    )
