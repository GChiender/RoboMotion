from trials import schedule, init
import numpy as np
import sys
from concurrent.futures import ProcessPoolExecutor
from torque.substeps import trace


def peaks(job):
    branch, sh, n, g = job
    a, b, c = schedule(sh, -1.3, n, g, 1, n)
    w = init(branch, 0.9, a)
    ok, d, r = trace(w, b, len(b), c)
    i = np.argmax(r["normal"][:960, 2])
    out = []
    for k in [i - i % 40 - 4, i - 1, i]:
        out.append(
            np.round(
                [
                    k * 0.5,
                    r["normal"][k, 2],
                    *r["q"][k, [2, 6, 10]],
                    *r["dq"][k, [2, 6, 10]],
                    *r["active"][k, [6, 10], 0],
                    *r["demand"][k, [6, 10]],
                ],
                3,
            )
        )
    return np.array(out)


if __name__ == "__main__":
    with ProcessPoolExecutor(max_workers=6) as ex:
        for res in ex.map(
            peaks,
            [
                (sys.argv[1], sh, n, g)
                for sh, n, gs in [
                    ("step", 150, [6, 9, 13, 36]),
                    ("smooth", 250, [4, 14]),
                ]
                for g in gs
            ],
        ):
            print(res[-1], res[0, 5:])
