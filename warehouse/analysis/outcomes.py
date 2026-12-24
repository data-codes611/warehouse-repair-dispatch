import numpy as np

from .metrics import read, domain, groups, export


def coverage():
    avg = read("controllers").groupby(["id", "method"])[["cost", "flow", "tail"]].mean()
    rows = []
    for metric in avg.columns:
        panel = avg[metric].unstack()
        excess = 100 * panel.div(panel.min(axis=1), axis=0) - 100
        for i, group in enumerate(groups):
            subset = excess.loc[domain(panel.index) == i]
            for method, values in subset.items():
                for limit in (5, 10):
                    count = (values <= limit).sum()
                    rows.append(
                        [
                            group,
                            metric,
                            method,
                            limit,
                            count,
                            len(values),
                            count / len(values),
                        ]
                    )
    export(
        "coverage",
        rows,
        ["panel", "outcome", "method", "tolerance_pct", "covered", "waves", "share"],
    )


def service(runs, lag):
    avg = runs.groupby(["block", "doors", "method"])[["flow", "tail"]].mean()
    gain = avg.xs("Plan", level="method") - avg.xs("Report", level="method")
    gain["both"] = (gain.round(8) > 0).all(axis=1)
    gain.to_csv("output/statistics/paired_effects.csv")

    keys = ["id", "method", "seed"]
    finish = read("service").groupby(keys + ["incident"]).finish.agg(["min", "max"])
    assert (
        finish.groupby(keys)["max"]
        .max()
        .equals(runs.set_index(keys).repair.sort_index())
    )
    events = finish.reset_index()
    rows = []
    for (doors, method), g in events.groupby(
        [(events.id // 10000 % 100) % 3 + 1, "method"]
    ):
        rows.append(
            [
                doors,
                method,
                len(g),
                100 * (g["min"] <= 100).mean(),
                100 * (g["max"] <= 100).mean(),
            ]
        )
    export(
        "recovery",
        rows,
        ["crossings", "method", "incidents", "reopened_pct", "restored_pct"],
    )

    rows = []
    for (layout, fleet, method), g in runs.loc[runs.doors == 1].groupby(
        ["map", "fleet", "method"]
    ):
        times = lag[g.index]
        rows.append([layout, fleet, method, times.size, 100 * (times <= 200).mean()])
    export("on_time", rows, ["layout", "robots", "method", "orders", "on_time_pct"])
