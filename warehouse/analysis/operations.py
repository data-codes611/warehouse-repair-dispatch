import json
from .outcomes import coverage
import numpy as np
import pandas as pd
from .metrics import names, groups, tag, read, meta, domain, qv, ci, comp, times, export


def timing(ix, records, name):
    records = records.groupby(["id", "method"]).mean(numeric_only=True)
    v = records.xs("Event", level=1)
    w = records.xs("Central", level=1)
    assert v.calls.eq(0).all() and (v.us > 0).all()
    rows = []
    idx = ix.assign(pool=domain(ix.id))
    for (g, f, k, p), chunk in idx.groupby(["pool", "fleet", "k", "pace"]):
        s = chunk.id
        u = w.loc[s]
        t = v.loc[s]
        assert len(s) == (24 if g == 0 else 12)
        rows.append(
            [
                groups[g],
                f,
                k,
                p,
                u.calls.mean(),
                u.fleet.mean(),
                t.fleet.mean(),
                *times(u.us),
                *times(t.us),
                u.us.mean() / t.us.mean(),
            ]
        )

    export(
        name,
        rows,
        [
            "Panel",
            "Robots",
            "Faults",
            "Pace",
            "Search / Calls",
            "Reviews / Search",
            "Reviews / Event",
            "Search time (µs) / Mean",
            "Search time (µs) / Median",
            "Search time (µs) / P90",
            "Event time (µs) / Mean",
            "Event time (µs) / Median",
            "Event time (µs) / P90",
            "Time / Ratio",
        ],
    )


def calculate():
    coverage()
    ix = meta("event").query("split=='event'").sort_values("id")
    assert len(ix) == 648 and ix.orderHash.nunique() == 648
    for file in ["controllers", "communication", "crossings"]:
        v = read(file)
        assert not v.duplicated(["id", "method", "seed"]).any()
        assert np.allclose(v.cost, (v.flow + v["tail"]) / 2, rtol=0, atol=1e-8)
        assert (v.groupby(["id", "method"]).size().isin([1, 5])).all()
    rows = []
    for (h, stratum), g in ix.groupby(["env", "stratum"]):
        alerts = [np.array(json.loads(v), int) for v in g.incidents]
        assert all(len(f) == k for f, k in zip(alerts, g.k))
        a = np.vstack(alerts)
        r = [
            names[h],
            {"exposure": "Weighted", "uniform": "Uniform"}[stratum],
            len(np.unique(a[:, 1])),
            np.mean([f[-1, 0] for f in alerts]),
        ]
        for j in [2, 3]:
            plan = np.array([f[:, j].sum() for f in alerts])
            obs = np.array([f[:, j + 2].sum() for f in alerts])
            r.extend(
                [
                    plan.mean(),
                    obs.mean(),
                    obs.std(ddof=1),
                    qv(obs, 90),
                    abs(plan - obs).mean(),
                ]
            )
        rows.append(r)

    export(
        "workload",
        rows,
        [
            "Layout",
            "Sampling",
            "Exposure / Sites",
            "Exposure / Final alert",
            "Repair work in steps / Planned",
            "Repair work in steps / Realized",
            "Repair work in steps / SD",
            "Repair work in steps / P90",
            "Repair work in steps / MAE",
            "Tow work in steps / Planned",
            "Tow work in steps / Realized",
            "Tow work in steps / SD",
            "Tow work in steps / P90",
            "Tow work in steps / MAE",
        ],
    )
    z = read("probes").sort_values(["seed", "epoch"])
    assert (
        len(z) == 10
        and (z.mainChecks == 72).all()
        and (z.verified == z.crewProbes + z.fleetProbes).all()
    )
    rows = []
    for a in z.itertuples():
        c, f = a.crewProbes, a.fleetProbes
        u, v = a.crewBranches, a.fleetBranches
        b = u + v
        rows.append(
            [
                a.seed,
                a.epoch,
                c,
                f,
                a.verified,
                u,
                v,
                b,
                100 * f / a.verified,
                u / c,
                a.replayedJobs,
                a.replayedJobs / b,
                a.J,
            ]
        )

    export(
        "branches",
        rows,
        [
            "Seed",
            "Epoch",
            "Probed events / Crew",
            "Probed events / Fleet",
            "Probed events / Verified",
            "Simulated branches / Crew",
            "Simulated branches / Fleet",
            "Simulated branches / Total",
            "Probe mix / Fleet %",
            "Probe mix / B / crew",
            "Replayed jobs / Total",
            "Replayed jobs / Per branch",
            "Training / Cost",
        ],
    )

    raw = read("controllers")
    assert len(raw) == 37584 and raw.method.nunique() == 14
    timed = raw[raw.method.isin(["Event", "Central"])]
    timing(ix, timed, "measured_timing")
    recorded = timed.drop(columns="us").merge(
        pd.read_csv("data/timing.csv"),
        on=["id", "method", "seed"],
        validate="one_to_one",
    )
    assert len(recorded) == len(timed)
    timing(ix, recorded, "original_timing")
    y = read("interruptions").copy()
    y["pool"] = domain(y.id)
    assert len(y) == 9720 and not y.duplicated(["id", "method", "seed"]).any()
    rows = []
    for (g, m, s), v in y.groupby(["pool", "method", "seed"]):
        x = v.joint.to_numpy()
        z = v.noCrewReport.to_numpy()
        d = np.round(z - x, 8)
        plus, equal, minus = comp(d)
        rows.append(
            [
                groups[g],
                tag(m),
                s,
                x.mean(),
                z.mean(),
                d.mean(),
                100 * d.mean() / x.mean(),
                plus,
                minus,
                100 * (plus + minus) / len(x),
                np.maximum(d, 0).mean(),
                np.maximum(-d, 0).mean(),
                np.mean(abs(d)),
                qv(d, 95),
            ]
        )

    export(
        "blackout",
        rows,
        [
            "Panel",
            "Training",
            "Seed",
            "Mean service cost / Intact",
            "Mean service cost / Off",
            "Mean service cost / Loss",
            "Mean service cost / Loss %",
            "Waves affected / Worse",
            "Waves affected / Better",
            "Waves affected / Any %",
            "Cost per wave / Harm",
            "Cost per wave / Relief",
            "Cost per wave / MAE",
            "Cost per wave / P95 loss",
        ],
    )
    channels = read("communication")
    y = channels.query("seed>0").pivot(
        index=["id", "seed"], columns="method", values="cost"
    )
    silent = y.Silent.unstack()
    queue = y.Report.unstack()
    assert silent.shape == queue.shape == (648, 5) and silent.index.equals(queue.index)
    rows = []
    for j in range(2):
        env = silent.index.to_numpy() // 10000 % 100
        for k in [-1] + list(range(6 * j, 6 * j + 6)):
            idx = (env // 6 == j) & (env != k)
            a = silent.values[idx]
            b = queue.values[idx]
            d = (a - b).mean(1)
            se = (a - b).mean(0)
            lo, hi = ci(d, 6 - int(k != -1))
            pos, tie, neg = comp(d)
            rows.append(
                [
                    groups[j],
                    len(a),
                    "None" if k < 0 else names[k],
                    a.mean(),
                    b.mean(),
                    d.mean(),
                    100 * d.mean() / a.mean(),
                    lo,
                    hi,
                    se.min(),
                    se.max(),
                    pos,
                    neg,
                ]
            )

    export(
        "omissions",
        rows,
        [
            "Panel",
            "Waves",
            "Omitted",
            "Service cost / Silent",
            "Service cost / Queue",
            "Service cost / Saving",
            "Service cost / Saving %",
            "Paired 95% CI / Lower",
            "Paired 95% CI / Upper",
            "Seed savings / Min",
            "Seed savings / Max",
            "Wave counts / Wins",
            "Wave counts / Losses",
        ],
    )
