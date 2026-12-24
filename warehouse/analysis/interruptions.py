import numpy as np
import pandas as pd
from .bootstrap import stat
from .panels import save, read


def calculate():
    rows = []
    seeds = []
    ids, _, a, _ = read("event", "controllers")
    signals = pd.read_csv("output/interruptions.csv")
    for method in ("Risk", "Event", "Stack"):
        data = signals[signals.method == method]
        assert np.array_equal(data.id, np.repeat(ids, 5))
        assert np.array_equal(data.seed, np.tile(np.arange(101, 106), len(ids)))

        def vals(key):
            return data[key].to_numpy().reshape(-1, 5).T

        full = vals("joint")
        assert np.allclose(full, a[method][:, :, -1], rtol=0, atol=1.0e-8)
        if method == "Event":
            assert np.allclose(vals("noBoth"), a["Mute"][:, :, -1], rtol=0, atol=1.0e-8)
        for pool, mask in [
            ("core", ids // 10000 % 100 < 6),
            ("gate", ids // 10000 % 100 >= 6),
        ]:
            for key in ["noCrewReport", "noPlan", "noBoth", "difference"]:
                diff = (
                    vals("noCrewReport") - vals("noPlan")
                    if key == "difference"
                    else vals(key) - full
                )[:, mask]
                tag = dict(method=method, pool=pool, signal=key)
                rows.append(
                    dict(
                        **tag,
                        **stat(diff.mean(0), 6),
                        minSeed=diff.mean(1).min(),
                        maxSeed=diff.mean(1).max()
                    )
                )
                for i, y in enumerate(diff):
                    seeds.append(dict(**tag, seed=i + 101, gain=y.mean()))

    save("signal_transfer", rows)
    save("signal_seeds", seeds)
