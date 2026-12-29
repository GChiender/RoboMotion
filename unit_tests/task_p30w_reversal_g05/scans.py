from pathlib import Path
import sys
from joined import Joined as Integrated
from check_grid import grid
from fixed_cases import rows
from baseline.short_history import key
from trials import cases

if __name__ == "__main__":
    root = Path(sys.argv[1])
    root.mkdir(exist_ok=True)
    for mode in sys.argv[2:]:
        out = root / (mode + ".csv")
        grid(out, mode, Integrated, "integrated")
        rr = rows(out)
        assert sorted(map(key, rr)) == sorted(cases(mode))
        prev = rows(
            Path(__file__).resolve().parent.parent
            / "task_p30w_short_g05"
            / "brake"
            / out.name
        )
        assert list(map(key, rr)) == list(map(key, prev))
        print(
            "different",
            sum({**a, "branch": ""} != {**b, "branch": ""} for a, b in zip(rr, prev)),
            "pre",
            sum(int(v["pre"]) for v in rr),
            flush=True,
        )
