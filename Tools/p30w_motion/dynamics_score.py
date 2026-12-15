"""Score an independent forward trajectory at native board publication times."""

import numpy as np


def rmse(a, axis=None):
    return np.sqrt(np.mean(np.square(a), axis=axis))


def quaternion_at(x, quaternions, query):
    # SLERP along the shorter arc. The limiting weights are linear at zero angle.
    upper = np.clip(np.searchsorted(x, query), 1, len(x) - 1)
    lower = upper - 1
    a, b = quaternions[lower], quaternions[upper]
    f = ((query - x[lower]) / (x[upper] - x[lower]))[:, None]
    dot = (a * b).sum(axis=1, keepdims=True)
    b = np.where(dot < 0, -b, b)
    angle = np.arccos(np.clip(abs(dot), 0, 1))
    # sinc(x/pi)=sin(x)/x, continuous at zero.
    wa = (1 - f) * np.sinc((1 - f) * angle / np.pi)
    wb = f * np.sinc(f * angle / np.pi)
    blended = wa * a + wb * b
    return blended / np.linalg.norm(blended, axis=1, keepdims=True)


def score(actual, sim):
    t0 = sim["t_ns"][0]
    x = sim["t_ns"] - t0  # Preserve sub-microsecond differences for Unix-nanosecond timestamps.
    sj, su = actual["tj"] > t0, actual["tu"] > t0
    joint_t = actual["tj"][sj] - t0
    imu_t = actual["tu"][su] - t0

    def difference(field, t, observed):
        predicted = np.column_stack([np.interp(t, x, col) for col in sim[field].T])
        if field in ("acc", "tau"):
            # The newly issued torque and its acceleration can jump at publication.
            # A native measurement strictly before that boundary belongs to the old command.
            right = np.searchsorted(x, t)
            before_change = sim["command_change"][right] & (t < x[right])
            predicted[before_change] = sim[field][right[before_change] - 1]
        return predicted - observed

    by_joint = {name: {} for name in sim["joint_names"].tolist()}
    aggregate = {}
    for field, unit in (("q", "rad"), ("dq", "rad_s"), ("tau", "reported_vs_model_nm")):
        err = difference(field, joint_t, actual[field][sj])
        metric = f"{field}_rmse_{unit}"
        aggregate[metric] = float(rmse(err))
        for joint, val in zip(by_joint.values(), rmse(err, axis=0)):
            joint[metric] = float(val)
    imu = actual["imu"][su]
    report = {}
    for field, cols, unit in (("acc", slice(0, 3), "m_s2"), ("gyro", slice(3, 6), "rad_s")):
        err = difference(field, imu_t, imu[:, cols])
        report[f"{field}_axis_rmse_{unit}"] = rmse(err, axis=0).tolist()
        report[f"{field}_vector_rmse_{unit}"] = float(rmse(np.linalg.norm(err, axis=1)))
    quat = imu[:, 6:10] / np.linalg.norm(imu[:, 6:10], axis=1, keepdims=True)
    predicted = quaternion_at(x, sim["quat_xyzw"], imu_t)
    separation = np.degrees(2 * np.arccos(np.clip(abs((quat * predicted).sum(axis=1)), 0, 1)))
    report["orientation_rmse_deg"] = float(rmse(separation))
    return {
        "counts": {"joint": len(joint_t), "imu": len(imu_t)},
        "aggregate": aggregate,
        "by_joint": by_joint,
        "imu": report,
        "scoring": "Native board samples in (t0,t1], zero fitted time shift. Linear state interpolation and "
        "orientation SLERP. Torque and acceleration use the preceding sample within a substep "
        "ending at an issued command change.",
    }
