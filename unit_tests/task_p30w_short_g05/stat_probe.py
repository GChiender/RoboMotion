from pathlib import Path
import sys
import numpy as np
from fixed_cases import rows

p = Path(__file__).resolve().parent
for f in sys.argv[1:]:
    data = rows(p / f)
    for b in dict.fromkeys(v["branch"] for v in data):
        for shape in ["step", "smooth"]:
            a = [v for v in data if v["shape"] == shape and v["branch"] == b]
            g = [
                v
                for v in a
                if (
                    6 <= int(v["pause"]) <= 13
                    if shape == "step"
                    else int(v["pause"]) in [4, 6, *range(10, 17)]
                )
                and float(v["w"]) < 0
                and int(v["sign"]) == 1
            ]
            if g and "rl_peak480_n" in g[0]:
                print(
                    b.split("pitch+")[-1],
                    shape,
                    "peak480,20avg,all,err",
                    [
                        tuple(round(q, 2) for q in (np.mean(x), max(x))) if x else None
                        for k in [
                            "rl_peak480_n",
                            "rl_peak20mean480_n",
                            "rl_peak_full_n",
                            "error",
                        ]
                        for x in [[abs(float(t[k])) for t in g if t[k]]]
                    ],
                )
                for v in a:
                    if int(v["pause"]) in (36, 39) and v["w"] == "-1.3":
                        print(
                            "  long",
                            *(
                                round(float(v[k]), 2)
                                for k in (
                                    "rl_peak480_n",
                                    "rl_peak20mean480_n",
                                    "rl_peak_full_n",
                                    "error",
                                )
                                if v[k]
                            ),
                        )
