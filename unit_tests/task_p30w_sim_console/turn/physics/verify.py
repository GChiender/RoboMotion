"""Review every predeclared test independently, including after first failure."""

from pathlib import Path
import csv

p = Path(__file__).resolve().parent
for case, ticks, n in [("A", 80, 9), ("B", 160, 3)]:
    read = lambda f: list(csv.DictReader((p / case / f).open()))
    for filename in ["steps.csv", "results.csv"]:
        assert (p / case / filename).read_bytes() == (
            p / (case + "2") / filename
        ).read_bytes()
    trials = read("results.csv")
    log = read("steps.csv")
    assert len(trials) == n and len(log) == n * (35 + ticks + 40 + 90)
    failures = []
    for item in trials:
        v, k = float(item["v"]), int(item["turn"])
        select = [s for s in log if float(s["v"]) == v and int(s["turn"]) == k]
        assert all(
            int(r["cmd_ms"]) == 20 * i
            and int(r["state_ms"]) == 20 * (i + 1)
            and int(r["contact"]) == 0
            and float(r["cmd_vy"]) == float(r["req_vy"]) == 0
            for i, r in enumerate(select)
        )
        assert all(
            float(r["cmd_vx"]) == v and float(r["req_wz"]) == 2 * v * k
            for r in select
            if r["phase"] == "curve"
        )
        assert all(
            float(r["cmd_vx"]) == v and float(r["req_wz"]) == 0
            for r in select
            if r["phase"] == "release"
        )
        assert float(select[-91]["cmd_wz"]) == 0
        assert (
            all(float(select[-1]["cmd_" + a]) == 0 for a in ("vx", "vy", "wz"))
            and select[-1]["still"] == "1"
        )
        assert (
            float(item["dx"]) > 0.05
            and float(item["post_x"]) > 0
            and item["stop"] == "True"
        )
        if k:
            ref = next(s for s in trials if s["v"] == item["v"] and not int(s["turn"]))
            assert (
                int(item["both"]) == ticks
                and k * float(item["yaw"]) > 0
                and k * (float(item["yaw"]) - float(ref["yaw"])) > 5
            )
            if (
                k * float(item["dy"]) <= 0
                or k * (float(item["dy"]) - float(ref["dy"])) <= 0.01
            ):
                failures.append((v, k))
    assert failures == ([(0.15, 1), (0.15, -1)] if case == "A" else [])
    print(
        f"{case} {len(log)} rows, byte-identical repeat, {n - len(failures)}/{n} passed, lateral failures {failures}"
    )
