"""Replay any already-generated angle entry. Verify failures from raw channels too."""

from functools import lru_cache
from hashlib import sha256
import json
import numpy as np
from approach_stage import FIX, keys, room_card, original_card
from approach_batch import HERE
from approach_waypoint import trial, MODES
from approach_review import verify
from joint_room import observe
from guard_review import ident
from queue_totals import checks
from queue_series import CHUNK
from stand_guard import inspect_tail
from core_v01.controller import LIMBS
from imu_quadrature import paired
from heading_repeat import verify_row
from review import check, close, rows
from motion_catalog import read_case
import fading

CASE = ("wheel_late", (1, 0.9, -1.3, 163, 1, 31))
VERSIONS = (*MODES, FIX)
SCOPES = ("screen", "development", "new", "extra", "fresh")


@lru_cache(None)
def positions(stage):
    return {k: i for i, k in enumerate(keys(stage))}


def select(name, key):
    check(name in VERSIONS, "未知方法")
    for stage in SCOPES:
        if key in positions(stage):
            i = positions(stage)[key]
            p = HERE / (name + "_" + stage) / f"data_{i // CHUNK * CHUNK:06d}.csv"
            if p.is_file():
                return stage
    raise ValueError("此方法尚无这条记录，不能当作已经复验")


def read_saved(name, stage, key):
    check(name in VERSIONS and stage in SCOPES, "invalid lookup")
    pos = positions(stage)
    check(key in pos, "missing input")
    path = HERE / (name + "_" + stage)
    identity = room_card if name == FIX else original_card
    check(
        json.loads((path / "selection.json").read_text())
        == identity(name, stage, keys(stage)),
        "controller changed",
    )
    i = pos[key]
    off = i // CHUNK * CHUNK
    d = rows(path / f"data_{off:06d}.csv")
    check(
        [ident(r) for r in d] == list(keys(stage)[off : off + CHUNK])
        and all(r["version"] == name for r in d),
        "inconsistent batch",
    )
    checks(d[i - off])
    return d[i - off]


def rerun(name, key):
    check(name in VERSIONS or name == fading.NAME, "unregistered method")
    if name == FIX:
        d, a, _ = observe(key)
    elif name == fading.NAME:
        with fading.activate():
            d, a = fading.suite.trial((name, *key))
    else:
        d, a = trial((name, key))
    return d, {k: str(x) for k, x in a.items()}


def failing(r):
    q = checks(r)
    flags = [k for k in ("pre", "wheel", "clips", "late_clips") if int(r[k])]
    if max(float(r["late_peak"]), float(r["late_pre"])) >= 15:
        flags.append("late_drive")
    flags.extend(k for k in ("over", "unsettled", "angle_fail") if q[k])
    check(bool(flags) == bool(q["fail"]), "unclassified failure")
    return flags


def review(d, r):
    method = r["version"]
    q = checks(r)
    n, j, a = (int(d[k]) for k in ("off", "start", "waypoint"))
    s, mu, z, count, g, m = ident(r)[1]
    stop = n + 200
    check(
        count <= a < 4 * count
        and j == a + g
        and j < n
        and len(d["request"]) == n + 500,
        "episode boundaries",
    )
    check(
        d["clips"].shape == (n + 500, 16)
        and d["pre"].shape == (n + 500, 4)
        and np.min(d["clips"]) >= 0,
        "actuator counters",
    )
    check(
        d["packet"].shape == (4 * n, 6)
        and not d["request"][n:].any()
        and not d["reference"][n:].any(),
        "zero tail",
    )
    check(
        np.all(d["request"][:a] == z)
        and not d["request"][a:j].any()
        and np.all(d["request"][j:n] * s * z > 0),
        "command direction",
    )
    close(d["body"][29:-11:40, 3:6], d["gyro"][1:], "gyro mismatch")
    paired(d, n)
    if method in VERSIONS:
        witness = verify(d, dict(r, version="horizon") if method == FIX else r)
    else:
        check(method == fading.NAME, "unknown legacy version")
        witness = dict(
            entry=float(r["first_error"]),
            gap=float(r["gap_turn"]),
            entry_speed=float(d["gyro"][a, 2]),
            slower_steps=0,
            held_s=0.0,
        )
    for k, v in [
        ("prior_sha", d["mit"][:j]),
        ("request_sha", d["request"][:stop]),
        ("packet_hash", d["packet"]),
        ("mit_hash", d["mit"][:stop]),
    ]:
        check(sha256(v.tobytes()).hexdigest() == r[k], k)
    for k, v in inspect_tail(d, float(r["target_deg"])).items():
        check(str(v) == r[k], k)
    heading = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    target = np.degrees(z * 0.02 * (count + s * m))
    close(
        [
            heading[a] - np.degrees(z * count * 0.02),
            heading[j] - heading[a],
            heading[n],
            np.linalg.norm(d["pos"][j:stop, :2] - d["pos"][j, :2], axis=1).max(),
        ],
        [float(r[k]) for k in ("first_error", "gap_turn", "release_deg", "max_xy")],
        "orientation or distance",
    )
    for h, angle, still in [
        (75, "short_error", "short_quiet"),
        (200, "error", "quiet500"),
        (500, "late_error", "late_still"),
    ]:
        start = n + h - 25
        close(
            np.median(heading[start : n + h]) - target, float(r[angle]), "final window"
        )
        w = d["body"][40 * start : 40 * (n + h), :6]
        quiet = (
            np.linalg.norm(w[:, :3], axis=1).max() < 0.03
            and np.linalg.norm(w[:, 3:], axis=1).max() < 0.06
        )
        check(int(quiet) == int(r[still]), "quietness")
    wheel = d["mit"][:stop, 12:, 1]
    hits = np.argwhere(abs(wheel) >= 15)
    check(
        (
            len(hits),
            int(np.sum(abs(d["pre"][:stop]) >= 15)),
            int(d["clips"][:stop].sum()),
        )
        == tuple(int(r[k]) for k in ("wheel", "pre", "clips")),
        "changed actuator limits",
    )
    b = d["body"][: 40 * stop]
    qw, qx, qy, qz = b[:, 6:].T
    gy = 2 * (qy * qz + qw * qx)
    gz = 1 - 2 * (qx * qx + qy * qy)
    rate = (gy * b[:, 4] + gz * b[:, 5]) / (gy * gy + gz * gz)
    force = d["normal"][: len(b)]
    rolling = np.lib.stride_tricks.sliding_window_view(force[:, 2], 40).mean(axis=1)
    close(
        [
            abs(wheel).max(),
            abs(d["pre"][:stop]).max(),
            abs(b[:, 5]).max(),
            abs(rate).max(),
            force.max(),
            force[:, 2].max(),
            rolling.max(),
        ],
        [
            float(r[k])
            for k in (
                "final_peak",
                "pre_peak",
                "cycle_wz",
                "cycle_psi_dot",
                "cycle_all_n",
                "cycle_rl_n",
                "cycle_rl_20n",
            )
        ],
        "physical peak",
    )
    return dict(
        sender=method,
        **witness,
        fail=int(q["fail"]),
        issues=" ".join(failing(r)),
        over=int(q["over"]),
        wheel=len(hits),
        wheel_tick=int(hits[0, 0]) if len(hits) else -1,
        wheel_motor=LIMBS[hits[0, 1]] if len(hits) else "",
        substeps=len(d["body"]),
        imu=len(d["packet"]),
        worst=float(q["all_angles"]),
        load=float(q["all_peak"]),
    )


def replay(code, name):
    base = read_case(code)
    k = ident(base)
    stage = select(name, k)
    old = read_saved(name, stage, k)
    out = []
    for reference in (base, old):
        d, r = rerun(reference["version"], k)
        verify_row(reference, r)
        out.append((review(d, r), r, d))
    return stage, k, out
