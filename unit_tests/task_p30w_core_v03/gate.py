"""No single average can hide a failed direction or a saturated actuator."""

import numpy as np
from core_v01.__main__ import CASES


def healthy(m):
    return bool(
        m["clips"] == 0 and 0 <= m["end_speed"] < 0.03 and 0 <= m["end_rate"] < 0.06
    )


def qualify(old, new):
    issues = []
    if not healthy(new):
        issues.append("braking_or_effort")
    if len(old["windows"]) != 2 or len(new["windows"]) != 2:
        return [*issues, "incomplete"]
    for i, (a, b) in enumerate(zip(old["windows"], new["windows"], strict=True)):
        for key in ("hz_diff", "wheel_mae_mean", "wheel", "leg", "relative_deg"):
            x, y = [
                w[key] if key != "relative_deg" else w["phase"][key] for w in (a, b)
            ]
            if not np.isfinite([x, y]).all() or not 0 <= y < x:
                issues.append(f"{i}.{key}")
        if b["phase"]["pairs"] != 66 or a["n"] != b["n"]:
            issues.append(f"{i}.incomplete")
    return issues


def flat_cases():
    return (
        [(k, v, 3.0) for k, v in CASES.items()]
        + [(f"vy{v:+.2f}", (0.0, v, 0.0), 3.0) for v in (0.01, -0.01, 0.03, -0.03)]
        + [
            (f"v{i:02d}_w{w:+.2f}", (i / 10.0, 0.0, w), 5.0)
            for i in range(1, 11)
            for w in (0.0, 0.18, -0.18, 0.36, -0.36)
        ]
    )
