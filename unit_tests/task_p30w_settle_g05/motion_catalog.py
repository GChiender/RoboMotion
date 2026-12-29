"""Bind a saved two-leg simulation to an immutable stage and one-based input index."""

import re, json
from review import BASE, check, rows
from heading_repeat import verify_row
from guard_review import ident
from queue_series import CHUNK
from queue_plan import groups, inputs, card
from queue_totals import classify, checks
import fading as current
import queue_suite


def reference(stage, i):
    if stage not in groups or type(i) is not int or not 0 <= i < 100000 - 1:
        raise ValueError("invalid record")
    return f"{stage}-{i + 1:05d}"


def decode(code):
    q = re.fullmatch(r"([a-z]+)-([0-9]{5})", code)
    if q is None or q[1] not in groups:
        raise ValueError("未知仿真编号")
    if not 0 < int(q[2]) <= len(inputs(q[1])):
        raise ValueError("编号超出记录范围")
    return q[1], int(q[2]) - 1


def read_case(code):
    stage, i = decode(code)
    d = BASE / (current.NAME + "_" + stage)
    check(
        json.loads((d / "selection.json").read_text())
        == card(stage, current.NAME, current.FILES),
        "源文件与固定记录不一致",
    )
    chunk = i // CHUNK * CHUNK
    a = rows(d / f"data_{chunk:06d}.csv")
    check([ident(r) for r in a] == inputs(stage)[chunk : chunk + CHUNK], "记录次序变化")
    r = a[i - chunk]
    check(r["version"] == current.NAME, "版本不一致")
    checks(r)
    return r


def build(bank):
    out = {}
    originals = {}
    for stage, items in bank.items():
        check([ident(r) for r in items] == inputs(stage), "group reordered")
        for i, r in enumerate(items):
            check(r["version"] == current.NAME, "version")
            k = ident(r)
            if k in out:
                verify_row(originals[k], r)
                out[k]["groups"] += " " + stage
                continue
            originals[k] = r
            q = classify(r)
            out[k] = dict(
                case=reference(stage, i),
                groups=stage,
                scope=stage if stage in ("new", "extra") else "development",
                **{
                    f: r[f]
                    for f in "label sign mu r n g m first_goal last_goal target_deg first_s active_s first_error gap_turn relative_error short_error error late_error cycle_wz cycle_psi_dot cycle_rl_20n max_xy late_last_ms proposed_tick held_tick interior_steps area_veto".split()
                },
                **q,
            )
    return list(out.values())


def replay(code):
    ref = read_case(code)
    label, k = ident(ref)
    with current.activate():
        d, r = queue_suite.trial((current.NAME, label, k))
    verify_row(ref, r)
    passed = not bool(r["extended_failed"])
    report = dict(
        simulator="MuJoCo",
        hardware=False,
        training=False,
        matched=True,
        case=code,
        task="record",
        mu=k[1],
        delay=label,
        controller_hz=50,
        imu_hz=200,
        guarded=True,
        brake_rule=current.NAME,
        extra_ticks=r["held_tick"],
        fading_hold=bool(r["area_veto"]),
        interior_steps=r["interior_steps"],
        zero_observation_s=10,
        all_pass=passed,
        records=[dict(metrics=r, gap_ms=k[4] * 20, passed=passed)],
    )
    return json.loads(
        json.dumps(report, default=lambda v: v.item(), allow_nan=False)
    ), [d]
