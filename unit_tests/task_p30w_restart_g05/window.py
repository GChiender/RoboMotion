"""Two-sided physical support window at the exact second turn request."""

from pathlib import Path
from itertools import groupby
import sys
import numpy as np
from fixed_cases import HERE, warm, tl, schedule, keycase
from torque.substeps import trace, PERIOD, LH, sample

N = 24 * PERIOD


def stats(name, shape, raw, start):
    sl = slice(start, start + N)
    margin = raw["margin"][sl, LH]
    f = raw["normal"][sl, 2]
    return dict(
        branch=name,
        shape=shape,
        start_ms=(start - N) * 0.5,
        min_margin_nm=margin.min(),
        min_at_ms=(start - N + margin.argmin()) * 0.5,
        clips=int((margin < 0).sum()),
        support_ms=0.5 * np.count_nonzero(f > 0),
        zero_max_ms=0.5
        * max((sum(1 for _ in g) for zero, g in groupby(f == 0) if zero), default=0),
        min_N=f.min(),
        peak_N=f.max(),
        peak_ms=(start - N + f.argmax()) * 0.5,
        mean_N=f.mean(),
        peak_20ms_N=np.convolve(f, np.ones(PERIOD) / PERIOD, mode="valid").max(),
        impulse_Ns=f.sum() * 0.0005,
    )


def run(out):
    out.mkdir(exist_ok=False)
    result = []
    for shape in ("step", "smooth"):
        before, after, _ = schedule(*keycase(shape))
        for name in ("carrier", "forecast"):
            w = warm(name, 0.9, before[:-24])
            status, d, raw = trace(w, np.r_[before[-24:], after[:24]], 48, None)
            assert status == "complete"
            if name == "carrier":
                old = raw
                ref = HERE / "torque" / "carrier" / f"{shape}_raw.npz"
            else:
                for k in raw:
                    np.testing.assert_array_equal(old[k][:N], raw[k][:N])
                ref = HERE / name / "substeps" / f"{name}_{shape}_raw.npz"
            with np.load(ref) as z:
                for k in raw:
                    np.testing.assert_array_equal(raw[k][N:], z[k][:N])
            result.extend(stats(name, shape, raw, j) for j in (0, N))
            data = [sample(raw, d, i) for i in range(2 * N)]
            for v in data:
                v["t_ms"] -= 480.0
                v["tick"] -= 24
            tl.table(out / f"{name}_{shape}.csv", data)
    tl.table(out / "support.csv", result)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
