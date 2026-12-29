"""Keep sensor sampling and packet arrival clocks separate on existing P30W data."""

import numpy as np
from time_weights import ca, real, integral, intervals, collect
from review import BASE, check, close, rows
from measure import tl


def match(t, h, target_t, target_h):
    for clock in (t, h, target_t, target_h):
        intervals(clock)
    check(len(t) == len(h) and len(target_t) == len(target_h), "unpaired clocks")
    i = real.prior(t, target_t)
    j = real.prior(h, target_h)
    check((target_t <= t[-1]).all() and (target_h <= h[-1]).all(), "outside capture")
    check((t[i] <= target_t).all() and (h[j] <= target_h).all(), "future sample")
    return i, j


def scale_parts(seconds, elapsed, angle, delta):
    check(
        np.isfinite((seconds, elapsed, angle, delta)).all()
        and min(seconds, elapsed) > 0,
        "duration",
    )
    scale = elapsed / seconds - 1.0
    return dict(
        board_s=seconds,
        host_s=elapsed,
        span_change_ms=1000 * (elapsed - seconds),
        scale_deg=angle * scale,
        variation_deg=delta - angle * scale,
    )


def check_archive():
    raw = ca.raw()
    meta = ca.read(ca.METADATA)
    items, _ = collect()
    joins = []
    durations = []
    sync = list(zip(raw["joint_names"], range(16), strict=True))
    check(len(set(x for x, _ in sync)) == 16, "axis order")
    for r in items:
        name = r["name"]
        a, b = meta[int(name[1:]) - 1]["command_intervals"][0]["board_ns"]
        span = [a, b + int(r["tail_ms"]) * 1_000_000]
        p, q = real.prior(raw["imu_board_ns"], np.array(span))
        duration = lambda k: (int(raw["imu_" + k][q]) - int(raw["imu_" + k][p])) * 1e-9
        r.update(
            scale_parts(
                duration("board_ns"),
                duration("host_mono_ns"),
                float(r["gyro_deg"]),
                r["host_final_deg"],
            )
        )
        if r["tail_ms"] != "0":
            continue
        for s in ("imu", "target", "state", "cmd", "gamepad"):
            t, h = raw[s + "_board_ns"], raw[s + "_host_mono_ns"]
            lo, hi = real.prior(t, np.array(span))
            st = slice(lo, hi + 1)
            board = (t[st] - t[lo]) * 1e-6
            host = (h[st] - h[lo]) * 1e-6
            offset = host - board
            if s == "imu":
                close(offset[-1], r["span_change_ms"], "same board time")
            durations.append(
                dict(
                    name=name,
                    status=r["source_status"],
                    stream=s,
                    frames=len(board),
                    board_ms=board[-1],
                    host_ms=host[-1],
                    span_change_ms=offset[-1],
                    min_relative_ms=offset.min(),
                    max_relative_ms=offset.max(),
                    host_max_gap_ms=np.max(np.diff(host)),
                    board_max_gap_ms=np.max(np.diff(board)),
                )
            )
        target = raw["target_board_ns"]
        idx = (target >= a) & (target < b)
        count = int(idx.sum())
        check(
            count > 0 and raw["state"].shape[1] == raw["target"].shape[1] == 16,
            "axis count",
        )
        for s in ("imu", "state"):
            t, h = raw[s + "_board_ns"], raw[s + "_host_mono_ns"]
            i, j = match(t, h, target[idx], raw["target_host_mono_ns"][idx])
            lag = (target[idx] - t[i]) * 1e-6
            other = (target[idx] - t[j]) * 1e-6
            old = i > j
            changed = i != j
            check(len(i) == count and np.all(lag >= 0), "missed requests")
            diff = raw[s][i] - raw[s][j]
            if s == "imu":
                change = np.degrees(
                    np.abs(real.yaw(raw[s][i, 6:10]) - real.yaw(raw[s][j, 6:10]))
                )
                yaw_max = change.max()
                speed_max = np.abs(diff[:, 5]).max()
                pos_max = ""
            else:
                yaw_max = ""
                speed_max = np.abs(diff[:, :, 1]).max()
                pos_max = np.abs(diff[:, :, 0]).max()
            joins.append(
                dict(
                    name=name,
                    status=r["source_status"],
                    stream=s,
                    target_count=count,
                    changed=int(changed.sum()),
                    older=int(old.sum()),
                    future=int((other < 0).sum()),
                    max_index_change=int(np.max(abs(i - j))),
                    board_max_age_ms=lag.max(),
                    by_receipt_max_age_ms=other.max(),
                    age_change_ms=np.max(np.abs(other - lag)),
                    imu_yaw_max_deg=yaw_max,
                    rate_max_rad_s=speed_max,
                    joint_pos_max_rad=pos_max,
                )
            )
    return items, joins, durations


def main():
    a, b, c = check_archive()
    dest = BASE / "sample_clocks"
    dest.mkdir(exist_ok=False)
    for name, data in zip(("integral", "alignment", "spans"), (a, b, c), strict=True):
        tl.table(dest / (name + ".csv"), data)
    for r in b:
        if r["stream"] == "imu":
            print(
                r["name"],
                r["target_count"],
                r["changed"],
                r["max_index_change"],
                *(
                    round(v, 5)
                    for v in (
                        r["board_max_age_ms"],
                        r["by_receipt_max_age_ms"],
                        r["imu_yaw_max_deg"],
                        r["rate_max_rad_s"],
                    )
                ),
            )
    for r in a:
        if r["tail_ms"] == "0":
            print(
                r["name"],
                *(
                    round(r[f], 5)
                    for f in ("span_change_ms", "scale_deg", "variation_deg")
                ),
            )


if __name__ == "__main__":
    main()
