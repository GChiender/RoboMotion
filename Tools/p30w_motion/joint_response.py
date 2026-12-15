"""Estimate publication-to-observed-motion delay from one offline MIT event window."""

from dataclasses import dataclass

import numpy as np


MS = 1_000_000
BASELINE_NS = 30 * MS
BOARD_GAP_NS = 4 * MS
HOST_GAP_NS = 20 * MS
FLOOR = np.array([0.0015, 0.02])  # rad, rad/s
CONFIRM_SAMPLES = 3
CONTROL = ["position", "velocity", "effort", "stiffness", "damping", "max_effort"]


@dataclass
class _CommandBlock:
    stamps: np.ndarray
    values: np.ndarray
    release_index: int
    ends_at_gap: bool
    starts_after_gap: bool
    release_mono: int | None


def _get(a, *keys):
    for key in keys:
        if key in a:
            return np.asarray(a[key])
    return None


def _columns(labels, required):
    names = list(map(str, labels))
    if len(names) != len(set(names)):
        raise ValueError("duplicate field or joint names")
    return [names.index(name) for name in required]


def _regions(t, valid, mono=None, epoch=None):
    """Half-open ranges of valid rows, including only locally increasing clocks."""
    t = np.asarray(t)
    if t.ndim != 1 or t.dtype.kind != "i" or t.dtype.itemsize != 8:
        raise ValueError("expected one signed 64-bit nanosecond timestamp per sample")
    if valid.shape != t.shape:
        raise ValueError("validity mask length differs from stream")
    if not len(t):
        return []
    dt = np.diff(t)
    split = (dt <= 0) | (dt > BOARD_GAP_NS)
    if mono is not None:
        dm = np.diff(mono)
        split |= (dm < 0) | (dm > HOST_GAP_NS)
    if epoch is not None:
        split |= epoch[1:] != epoch[:-1]
    starts = np.flatnonzero(valid & np.r_[True, split | ~valid[:-1]])
    ends = np.flatnonzero(valid & np.r_[split | ~valid[1:], True]) + 1
    return list(zip(starts, ends))


def _valid(w, t, *names):
    mask = _get(w, *names)
    return np.ones(len(t), dtype=bool) if mask is None else mask.astype(bool, copy=True)


def _feedback(w, j):
    t = _get(w, "state_send_ns", "send_ns")
    mono = _get(w, "state_mono_ns", "mono_ns")
    epoch = _get(w, "state_epoch")
    valid = _valid(w, t, "state_valid", "joint_observation_valid")
    if "state" in w:
        kq, kd = _columns(w["state_fields"], ["position", "velocity"])
        q, dq = w["state"][:, j, kq], w["state"][:, j, kd]
        for field, expected in (("err_num", 0), ("state_num", 4096)):
            if field in w["state_fields"]:
                index, = _columns(w["state_fields"], [field])
                valid &= w["state"][:, j, index] == expected
    else:
        q, dq = w["q"][:, j], w["dq"][:, j]
        for field, expected in (("err_num", 0), ("state_num", 4096)):
            if field in w:
                valid &= w[field][:, j] == expected
    valid &= np.isfinite(q) & np.isfinite(dq)
    return t, np.column_stack([q, dq]), _regions(t, valid, mono, epoch), mono


def _sample_model(sim, j, feedback, wheel):
    """Interpolate model samples only inside both streams' contiguous, valid support."""
    st, _, observed_regions, mono = feedback
    model_t = sim["t_ns"]
    values = np.column_stack([sim["q"][:, j], sim["dq"][:, j]])
    model_regions = _regions(model_t, np.isfinite(values).all(axis=1))
    grid = np.full((len(st), 2), np.nan)
    regions = []
    if np.any(np.diff(model_t) <= 0):
        return st, grid, regions, mono  # The replay is required to have one unambiguous board clock.
    for a, b in model_regions:
        time = model_t[a:b] - model_t[a]  # Subtract before conversion to floating point.
        q = np.unwrap(values[a:b, 0]) if wheel else values[a:b, 0]
        for start, end in observed_regions:
            left = start + np.searchsorted(st[start:end], model_t[a])
            right = start + np.searchsorted(st[start:end], model_t[b-1], side="right")
            if right > left:
                t = st[left:right] - model_t[a]
                grid[left:right, 0] = np.interp(t, time, q)
                grid[left:right, 1] = np.interp(t, time, values[a:b, 1])
                regions.append((left, right))
    return st, grid, regions, mono


def _effort(cmd, q, dq):
    pos, vel, ff, kp, kd, cap = cmd.T
    return np.clip(ff + kp * (pos - q) + kd * (vel - dq), -cap, cap)


def _command_stop(cmd, stamps, idx, effort):
    """Censor competing excitation at its board timestamp. A sampled ramp is one input."""
    delta = np.diff(effort, prepend=effort[0])
    changed = np.flatnonzero(np.abs(delta) > 1e-9)
    later = changed[changed > idx]
    if not len(later):
        return None
    # At least three consecutive publications varying the same controls with like-signed
    # increments provide evidence for a continuous ramp. A held interval ends it.
    last = idx
    fields = np.abs(cmd[idx] - cmd[idx - 1]) > 1e-9
    for i in later:
        ratio = delta[i] / delta[last]
        if (i != last + 1 or not .25 <= ratio <= 4
                or not np.array_equal(np.abs(cmd[i] - cmd[i - 1]) > 1e-9, fields)):
            break
        last = i
    if last - idx < 2:
        return int(stamps[later[0]])
    after = later[later > last]
    return int(stamps[after[0]]) if len(after) else None


def _result(status, **fields):
    return dict(status=status, delay_ms=None, interval_ms=None, channel=None,
                first_feedback_ns=None, confirmation_ns=None) | fields


def _measure(command, feedback, onset, wheel, partial_after):
    tx, cmd, idx = command.stamps, command.values, command.release_index
    st, values, regions, mono = feedback
    containing = []
    for s, e in regions:
        if st[s] <= onset <= st[e - 1]:
            # After a reboot two recorded blocks can have overlapping board times.
            # Use host receipt only to select the block. Delays use board time throughout.
            if mono is not None and command.release_mono is not None:
                right = s + np.searchsorted(st[s:e], onset)
                adjacent = mono[max(s, right-1):right+1]
                if np.min(np.abs(adjacent - command.release_mono)) > HOST_GAP_NS:
                    continue
            containing.append((s, e))
    if len(containing) != 1:
        return _result("quality_boundary" if len(st) and st.min() <= onset <= st.max()
                       else "insufficient_baseline")
    s, e = containing[0]
    end_at_gap = e < len(st)
    st, values = st[s:e], values[s:e].copy()
    if wheel:
        values[:, 0] = np.unwrap(values[:, 0])
    first = np.searchsorted(st, onset - BASELINE_NS)
    post = np.searchsorted(st, onset)
    base = values[first:post]
    short_state = len(base) < 6 or st[first] > onset - BASELINE_NS + BOARD_GAP_NS
    short_command = not idx or tx[0] > onset - BASELINE_NS + BOARD_GAP_NS
    if short_state or short_command:
        gap = (short_state and s > 0) or (short_command and command.starts_after_gap)
        return _result("quality_boundary" if gap else "insufficient_baseline")
    center = np.median(base, axis=0)
    threshold = np.maximum(FLOOR, 6 * 1.4826 * np.median(abs(base - center), axis=0))
    evidence = dict(baseline_samples=len(base), q_threshold_rad=float(threshold[0]),
                    dq_threshold_rad_s=float(threshold[1]))
    # Use the actual encoder coordinate (it may wrap once per revolution) in the MIT law.
    effort = _effort(cmd, feedback[1][s + post - 1, 0], center[1])
    change = float(effort[idx] - effort[idx - 1])
    evidence["command_effort_change_nm_at_baseline"] = change
    if abs(change) <= 1e-9:
        return _result("no_effective_change", **evidence)
    before = np.searchsorted(tx, onset - BASELINE_NS, side="left")
    if np.any(np.abs(np.diff(effort[max(0, before - 1):idx])) > 1e-9):
        return _result("ambiguous_command", **evidence)
    # Inspect sustained baseline excursions, including motion in the last two samples.
    moving = np.abs(base[:, 1]) > threshold[1]
    midpoint = len(base) // 2
    drift = np.median(base[midpoint:, 0]) - np.median(base[:midpoint, 0])
    stop = _command_stop(cmd, tx, idx, effort)
    # A recorded discontinuity censors at the final known-good frame. The normal end
    # of a clip can hold its final publication for at most one permitted stream gap.
    last_tx = int(tx[-1]) + (0 if command.ends_at_gap else BOARD_GAP_NS)
    end = np.searchsorted(st, last_tx, side="right")
    if stop is not None:
        end = min(end, np.searchsorted(st, stop))
    # Sub-threshold velocity can mimic a later position onset only if it can accumulate an
    # observable displacement within this uninterrupted response window. Apply the same
    # test to sensors and simulation, including numerical settling in a stationary model.
    baseline_t = (st[first:post] - onset) / 1e9
    separation = np.median(baseline_t[midpoint:]) - np.median(baseline_t[:midpoint])
    predicted = center[1] * separation
    horizon = (int(st[max(post - 1, end - 1)]) - onset) / 1e9 - np.median(baseline_t)
    speed = max(abs(center[1]), abs(drift) / separation)
    ongoing_drift = (abs(drift - predicted) <= 0.5 * abs(predicted)
                     and speed * horizon >= threshold[0])
    if np.any(moving[:-1] & moving[1:]) or abs(drift) > FLOOR[0] or ongoing_drift:
        return _result("preexisting_motion", **evidence)
    signed = (values[post:end] - center) * np.sign(change)
    # Both signs are inspected. An earlier sustained opposite movement makes attribution ambiguous.
    candidates = []
    if len(signed) >= CONFIRM_SAMPLES:
        for direction in (1, -1):
            over = signed * direction >= threshold
            hit = over[:-2] & over[1:-1] & over[2:]
            for channel in range(2):
                indices = np.flatnonzero(hit[:, channel])
                if len(indices):
                    candidates.append((post + int(indices[0]), direction, channel))
    if candidates:
        k, direction, axis = min(candidates)
        if k == post and direction * np.sign(change) * (base[-1, axis] - center[axis]) >= threshold[axis]:
            return _result("preexisting_motion", **evidence)
        if any(sign < 0 and start < k + CONFIRM_SAMPLES for start, sign, _ in candidates):
            return _result("opposite_motion", **evidence)
        hi = (int(st[k]) - onset) / MS
        lo = max(0, int(st[k-1]) - onset) / MS
        return _result("estimated", delay_ms=hi, interval_ms=[lo, hi], channel=("q", "dq")[axis],
                       first_feedback_ns=int(st[k]), confirmation_ns=int(st[k+CONFIRM_SAMPLES-1]),
                       **evidence)
    if stop is not None and stop <= min(last_tx, int(st[-1])):
        status = "ambiguous_command"
    elif end_at_gap or command.ends_at_gap:
        status = "quality_boundary"
    elif partial_after or len(signed) < CONFIRM_SAMPLES:
        status = "truncated"
    else:
        status = "no_response"
    return _result(status, **evidence)


def estimate_response(window, event, sim=None):
    """Return one JSON-compatible row per affected joint and distinct declared release."""
    names = list(map(str, window["joint_names"]))
    _columns(names, names)
    sim_order = _columns(sim["joint_names"], names) if sim is not None else None
    fields = _columns(window["target_fields"], CONTROL)
    tx = _get(window, "target_send_ns", "raw_target_send_ns")
    mono = _get(window, "target_mono_ns", "raw_target_mono_ns")
    commands = _get(window, "target", "raw_target")[:, :, fields]
    epochs = _get(window, "raw_target_epoch", "target_epoch")
    valid = _valid(window, tx, "raw_target_valid", "target_valid")
    changes = event["changes"]
    if any(c["joint"] not in names or c["field"] not in CONTROL + ["heart"] for c in changes):
        raise ValueError("event contains an unknown joint or control field")
    results = []
    for j, name in enumerate(names):
        declared = [c for c in changes if c["joint"] == name and c["field"] in CONTROL]
        if not declared:
            continue
        cmd = commands[:, j]
        mask = valid & np.isfinite(cmd).all(axis=1) & (cmd[:, 3:] >= 0).all(axis=1)
        regions = _regions(tx, mask, mono, epochs)
        real = _feedback(window, j)
        wheel = name.endswith("_foot_joint")
        model = _sample_model(sim, sim_order[j], real, wheel) if sim is not None else None
        partial = bool(event.get("partial_after", False))
        # Several fields may change at a single publication. Compare the complete MIT
        # law once there. Independent releases in the same grouped clip each get a result.
        releases = {}
        for c in declared:
            key = c.get("mono_ns", c["send_ns"]), c["send_ns"]
            releases[key] = releases.get(key, True) and c.get("onset", True)
        for (received, stamp), is_onset in sorted(releases.items()):
            onset = int(stamp)
            match = tx == onset
            if mono is not None and any("mono_ns" in c for c in declared):
                match &= mono == received
            indices = np.flatnonzero(match)
            command = None
            if is_onset and len(indices) == 1:
                idx = int(indices[0])
                for start, end in regions:
                    if start <= idx < end:
                        command = _CommandBlock(tx[start:end], cmd[start:end], idx-start,
                                                ends_at_gap=end < len(tx), starts_after_gap=start > 0,
                                                release_mono=int(mono[idx]) if mono is not None else None)
                        break
            row = dict(joint=name, command_ns=onset)
            for label, trace in (("real", real), ("sim", model)):
                if trace is None:
                    continue
                if command is None:
                    row[label] = _result("quality_boundary" if is_onset else "ongoing_command")
                else:
                    row[label] = _measure(command, trace, onset, wheel, partial)
            results.append(row)
    return dict(event_id=event.get("id"), joints=results, clock="board publication ns",
                metric="First direction-consistent, sustained q or dq departure after MIT publication",
                delay_definition="First sampled threshold crossing minus release in ms. The interval brackets "
                                 "the crossing using adjacent publications and is clipped at zero.",
                baseline_ms=BASELINE_NS / MS, noise_mad_multiplier=6 * 1.4826,
                floor_q_rad=float(FLOOR[0]), floor_dq_rad_s=float(FLOOR[1]),
                confirmation_samples=CONFIRM_SAMPLES,
                comparison="Simulated q/dq are linearly interpolated within valid contiguous replay "
                           "and observed coverage at native measured feedback publications. Both traces "
                           "use their own pre-release median and scaled MAD with the same physical floors.",
                interpretation="The interval brackets a sampled motion threshold. Controller, mechanics and "
                               "feedback publication timing all contribute. Simultaneous joint commands "
                               "can produce coupled motion.")
