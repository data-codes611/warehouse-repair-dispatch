from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
from .bootstrap import stat
from .panels import names as source_names

D = Path("output")
names = [
    k.replace("Rack", "Rack ").replace("Open", "Open ").strip() for k in source_names
]
groups = ["Original", "Stress"]


def tag(k):
    return {
        "Report": "Queue",
        "Silent": "Silent",
        "Risk": "Joint",
        "Stack": "Separate",
        "Central": "Search",
        "Static": "Rule",
        "Base": "F11",
        "Mute": "Muted",
        "SwapCrew": "Rule crew",
        "SwapFleet": "Rule fleet",
        "SoloCrew": "Crew only",
        "SoloFleet": "Fleet only",
    }.get(k, k)


@lru_cache(None)
def read(s):
    return pd.read_csv(D / (s + ".csv"))


def meta(s):
    return pd.read_csv(D / "inputs" / (s + ".csv"))


def domain(x):
    return np.where(np.asarray(x) // 10000 % 100 < 6, 0, 1)


def qv(x, q):
    return float(np.percentile(x, q))


def ci(x, strata=1):
    a = stat(np.array(x), strata)
    return [a["lo"], a["hi"]]


def comp(x):
    y = np.round(x, 8)
    return [(y > 0).sum(), (y == 0).sum(), (y < 0).sum()]


def times(x):
    return [x.mean(), np.median(x), qv(x, 90)]


def export(name, rows, columns):
    df = pd.DataFrame(rows, columns=columns)
    assert len(df) > 0 and df.notna().all().all()
    df.to_csv(D / "statistics" / (name + ".csv"), index=False)
