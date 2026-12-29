from pathlib import Path
from fixed_cases import rows
import numpy as np
import sys

rr = rows(Path(sys.argv[1]))
for label in sorted(set(r["label"] for r in rr)):
    vv = [r for r in rr if r["label"] == label]
    bad = [
        r["pause"]
        for r in vv
        if r["clips"] != "0" or r["touch"] != "0" or r["good"] != "1"
    ]
    vals = [r for r in vv if 6 <= int(r["pause"]) <= 13]
    x = np.array(
        [
            [
                abs(float(r[k]))
                for k in ("early", "smooth", "full", "four", "error", "xy")
            ]
            for r in vals
        ]
    )
    print(label, bad, np.round(x.max(axis=0), 3), np.round(x.mean(axis=0), 3))
