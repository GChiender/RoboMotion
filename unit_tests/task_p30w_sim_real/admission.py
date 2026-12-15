"""Read-only input selection and screening for the P30W equivalence study."""
import numpy as np


def turn_issues(terminal_error, yaw_rmse, tilt_error, real_return, sim_return):
    if not np.isfinite([terminal_error, yaw_rmse, tilt_error, real_return, sim_return]).all():
        raise ValueError("non-finite trajectory metric")
    issues = []
    if abs(terminal_error) > 1:
        issues.append("terminal")
    if yaw_rmse > 1:
        issues.append("trajectory")
    if tilt_error > 5:
        issues.append("tilt")
    if real_return and real_return * sim_return <= 0:
        issues.append("return_direction")
    return issues


def check_imu(stamps, imu):
    if not np.isfinite(imu).all() or imu.shape != (len(stamps), 10) or not len(stamps):
        raise ValueError("non-finite or incomplete IMU")
    start = 0
    for i in range(1, len(stamps)):
        if not np.array_equal(imu[i, :6], imu[i-1, :6]):
            start = i
        elif stamps[i] - stamps[start] >= 100_000_000:
            raise ValueError(f"frozen IMU candidate at {stamps[start]}")


def check_partition(rows):
    ids, sources, anchors, runs = {}, set(), set(), set()
    for r in rows:
        parent = r["capture_id"]
        if ids.setdefault(r["session"], parent) != parent:
            raise ValueError("mixed capture identities")
        if r["native_sha256"] in sources:
            raise ValueError("duplicated native recording")
        sources.add(r["native_sha256"])
        for t in r["anchors"]:
            if t in anchors:
                raise ValueError("duplicated anchor")
            anchors.add(t)
        if "trial" in r:
            uid = r["trial"]["run_uuid"]
            if uid in runs:
                raise ValueError("duplicate trial")
            runs.add(uid)
    if not {"A", "C"} <= ids.keys() or len(set(ids.values())) != len(ids):
        raise ValueError("not independent captures")


def check_heart(seq):
    if (seq.ndim != 2 or seq.shape[1] != 16 or not len(seq) or not np.isfinite(seq).all()
            or not np.all((seq>=0) & (seq<200)) or np.any(seq!=seq[:, :1])
            or np.any(np.diff(seq,axis=0)%200 != 1)):
        raise ValueError("broken MIT command sequence")
