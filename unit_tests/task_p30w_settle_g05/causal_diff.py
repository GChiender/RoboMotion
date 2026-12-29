"""Localize any byte or value differences between ordered input and batch simulation."""

import causal as c, sys
from preflight import bind, contract
import numpy as np
from hashlib import sha256


def probe(i):
    cfg = contract.PLAN[i]
    with bind(False):
        a, d = contract.run_ref(contract.rep.plan(cfg)[0], cfg, 0.7, False)
        _, b = contract.run_ref(contract.rep.plan(cfg)[0], cfg, 0.7, True)
    capture = []

    def observe(frame, event, arg):
        if frame.f_code == c.one.__code__ and event == "return":
            capture.extend(frame.f_locals["fields"])

    sys.setprofile(observe)
    try:
        c.one((i, cfg, 0.7))
    except ValueError as ex:
        print(ex)
    finally:
        sys.setprofile(None)
    for (n, a), field in zip(d.items(), capture, strict=True):
        r = np.asarray(field)
        print(
            i,
            n,
            a.dtype,
            r.dtype,
            np.count_nonzero(a != r),
            abs(a - r).max(),
            a.tobytes() == r.tobytes(),
            b[n].tobytes() == r.tobytes(),
            np.count_nonzero(np.signbit(a) != np.signbit(r)),
        )
        if np.any(a != r):
            for j in list(np.argwhere(a != r))[:3]:
                print(j, a[tuple(j)], r[tuple(j)])


if __name__ == "__main__":
    probe(int(sys.argv[1]))
