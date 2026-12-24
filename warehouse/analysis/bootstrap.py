from functools import lru_cache
import numpy as np


@lru_cache(maxsize=5)
def boot(m, n):
    rng = np.random.default_rng(3503)
    return (
        rng.integers(0, n, size=(3000, m, n), dtype=np.int32)
        + n * np.arange(m, dtype=np.int32)[None, :, None]
    ).reshape(3000, -1)


def stat(x, m):
    z = np.round(x, 8)
    assert len(z) % m == 0
    b = boot(m, len(z) // m)
    lo, hi = np.percentile(z[b].mean(axis=1), [2.5, 97.5])
    return dict(
        n=len(z),
        gain=z.mean(),
        lo=lo,
        hi=hi,
        win=(z > 0).sum(),
        tie=(z == 0).sum(),
        lose=(z < 0).sum(),
        median=np.median(z),
        worst=z.min(),
        best=z.max(),
    )
