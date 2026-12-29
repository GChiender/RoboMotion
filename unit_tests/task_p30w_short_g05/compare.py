import sys
import csv
from pathlib import Path
import numpy as np

for f in sys.argv[1:]:
    a = list(csv.DictReader((Path(__file__).parent / f).open(encoding="utf-8-sig")))
    for b in dict.fromkeys(v["branch"] for v in a):
        rr = [v for v in a if v["branch"] == b]
        r = [
            v
            for v in rr
            if (
                v["shape"] == "step"
                and 6 <= int(v["pause"]) <= 13
                or v["shape"] == "smooth"
                and int(v["pause"]) in (4, 6, *range(10, 17))
            )
        ]
        print(
            b.split("hold+yaw")[-1],
            sum(v["stopped"] != "1" for v in rr),
            sum(int(v["clips"]) > 0 for v in rr),
            sum(int(v["wheel_limit"]) > 0 for v in rr),
            *[
                tuple(np.round([np.mean(x), max(x)], 1).tolist()) if x else None
                for k in (
                    "rl_peak480_n",
                    "rl_peak20mean480_n",
                    "rl_peak_full_n",
                    "error",
                )
                for x in [[abs(float(v[k])) for v in r if v[k]]]
            ],
        )
