import csv
import sys
from pathlib import Path

for name in sys.argv[1:]:
    folder = Path(name)
    for file in ("chains", "stress"):
        if not (folder / (file + ".csv")).is_file():
            continue
        for r in csv.DictReader((folder / (file + ".csv")).open(encoding="utf-8-sig")):
            if (
                file == "chains"
                and r["mu"] != "0.5"
                or file == "stress"
                and (
                    int(r["clips"])
                    or int(r["touch"])
                    or r["outcome"] != "complete"
                    or r["stop_ok"] != "1"
                )
            ):
                keys = "branch mu event rate shape outcome clips hips thighs calves touch peak_tilt_deg peak_xy_m err600"
                print(
                    *(
                        round(float(r[k]), 3) if "." in r[k] else r[k]
                        for k in keys.split()
                        if k in r
                    )
                )
