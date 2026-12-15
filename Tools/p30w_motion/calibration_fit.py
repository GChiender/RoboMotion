"""Train bounded, effective MIT latency and passive joint viscosity on isolated releases."""

import hashlib
import json

import numpy as np

from dynamics import MAX_DELAY_MS, MAX_EXTRA_DAMPING, IneligibleWindow, inputs, parameter_arrays, simulate
from joint_response import BASELINE_NS, CONTROL, FLOOR, estimate_response
from replay import JOINTS

MS = 1_000_000
HISTORY_NS = MAX_DELAY_MS * MS
POST_NS = 100 * MS
MAX_PREROLL_NS = 1500 * MS
MAX_TRIALS = 3
DELAY_GRID_MS = (0, 2, 4, 8, 12, 20, 32, MAX_DELAY_MS)
DAMPING_GRID = (0, 0.125, 0.25, 0.5, MAX_EXTRA_DAMPING)


def factory_parameters():
    return {name: {"delay_ms": 0.0, "extra_damping_nm_s_rad": 0.0} for name in JOINTS}


def parameter_fingerprint(parameters):
    delay, damping = parameter_arrays(parameters)
    # JSON permits integer, float and signed zero spellings of the same actuator parameter.
    drag = (damping.astype(np.float64) + 0.0).tolist()
    encoded = json.dumps([delay.tolist(), drag], separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def prepare_window(window):
    """Use one common native initial state and genuine prehistory for all delay hypotheses."""
    t0, t1, *_ = inputs(window)  # validate the full original event, including masks and epochs
    st = window["send_ns"]
    lower = max(t0, int(window["raw_target_send_ns"][0]) + HISTORY_NS)
    indices = np.flatnonzero((st >= lower) & (st < t1))
    # A board publication can already exist yet still arrive after this state packet on the host.
    for key in ("target", "imu"):
        t = window["raw_" + key + "_send_ns"]
        m = window["raw_" + key + "_mono_ns"]
        order = "raw_" + key + "_order"
        prior = t.searchsorted(st[indices], "right") - 1
        ok = prior >= 0
        prior = np.maximum(prior, 0)
        h = window["mono_ns"][indices]
        received = m[prior] < h
        if order in window and "state_order" in window:
            received |= (m[prior] == h) & (window[order][prior] < window["state_order"][indices])
        indices = indices[ok & received & (h - m[prior] <= 20 * MS)]
    if not len(indices):
        raise IneligibleWindow("Insufficient continuous command prehistory for 40 ms delay comparison")
    return inputs(window, start_ns=int(st[indices[0]]), history_ns=HISTORY_NS)


def predict(robot, prepared, parameters=None):
    sim = simulate(robot, *prepared[:5], parameters=parameters)
    for key in ("command_index", "effective_command_index"):
        if key in sim:
            sim[key] += prepared[7]
    return sim


def _trials(training):
    """Keep only short native-data trials. Never admit another copy of one release/window."""
    selected = {name: [] for name in JOINTS}
    selected_ranges = {name: [] for name in JOINTS}
    counts = {name: 0 for name in JOINTS}
    seen = set()
    for key, event, prepared in training:
        t0, t1, initial, tc, cmd, measured, *_ = prepared
        feedback = dict(
            send_ns=measured["tj"],
            q=measured["q"],
            dq=measured["dq"],
            raw_target_send_ns=tc,
            raw_target=cmd,
            joint_names=JOINTS,
            target_fields=CONTROL,
        )
        response = estimate_response(feedback, event)
        session = event.get("session_id", key.rpartition("/")[0])
        for row in response["joints"]:
            name, onset = row["joint"], row["command_ns"]
            stamp = (session, name, onset)
            if stamp in seen or row["real"]["status"] != "estimated":
                continue
            j = JOINTS.index(name)
            end = min(t1, onset + POST_NS)
            if not BASELINE_NS <= onset - t0 <= MAX_PREROLL_NS or end <= onset:
                continue
            # A change of another MIT axis in the forecast can excite the same joint by coupling.
            # Fit only independently driven trials; evaluation may use arbitrary multi-axis commands.
            cmd_end = int(tc.searchsorted(end, side="right"))
            active = np.any(np.diff(cmd[:cmd_end], axis=0) != 0, axis=(0, 2))
            if np.count_nonzero(active) != 1 or not active[j]:
                continue
            mask = (measured["tj"] > onset) & (measured["tj"] <= end)
            if np.count_nonzero(mask) < 6:
                continue
            seen.add(stamp)
            counts[name] += 1
            trials = selected[name]
            if len(trials) == MAX_TRIALS or any(trial[0] == key for trial in trials):
                continue
            stamps = measured["tj"][mask]
            bounds = selected_ranges[name]
            if any(s == session and lo <= stamps[-1] and stamps[0] <= hi for s, lo, hi in bounds):
                continue
            bounds.append((session, stamps[0], stamps[-1]))
            observed = np.stack([measured[k][mask, j] for k in ("q", "dq")], axis=1)
            trials.append(
                (
                    key,
                    onset,
                    (t0, end, initial, tc[:cmd_end].copy(), cmd[:cmd_end].copy()),
                    stamps - t0,
                    observed,
                )
            )
    return selected, counts


def _fit_axis(robot, name, trials):
    j = JOINTS.index(name)
    profile = factory_parameters()
    samples = sum(len(trial[-1]) for trial in trials)
    residuals = {}

    def residual(delay, drag):
        pair = (delay, drag)
        if pair not in residuals:
            profile[name].update(delay_ms=float(delay), extra_damping_nm_s_rad=float(drag))
            errors = []
            for _, _, args, stamps, observed in trials:
                sim = simulate(robot, *args, parameters=profile)
                x = sim["t_ns"] - args[0]
                predicted = np.stack([np.interp(stamps, x, sim[k][:, j]) for k in ("q", "dq")], axis=1)
                # Equal weight per release. Scales are the response detector's native physical floors.
                errors.append(((predicted - observed) / FLOOR / np.sqrt(2 * len(stamps))).ravel())
            residuals[pair] = np.concatenate(errors)
        return residuals[pair]

    def loss(pair):
        err = residual(*pair)
        return float(np.linalg.norm(err) / np.sqrt(len(trials)))

    coarse = [(lag, drag) for lag in DELAY_GRID_MS for drag in DAMPING_GRID]
    best = min(coarse, key=loss)

    def neighbors(grid, current):
        i = grid.index(current)
        return [current] + [(current + grid[k]) / 2 for k in (i - 1, i + 1) if 0 <= k < len(grid)]

    local = [
        (lag, drag) for lag in neighbors(DELAY_GRID_MS, best[0]) for drag in neighbors(DAMPING_GRID, best[1])
    ]
    best = min(local, key=loss)
    baseline, candidate = loss((0, 0)), loss(best)
    # Test separate delay and viscosity directions near the solution. Short, slow or saturated
    # trials can have little sensitivity, or two nearly collinear sensitivity vectors.
    lag_probe = best[0] + (2 if best[0] <= MAX_DELAY_MS - 2 else -2)
    drag_probe = best[1] + (0.125 if best[1] <= MAX_EXTRA_DAMPING - 0.125 else -0.125)
    sensitivities = np.stack(
        [residual(lag_probe, best[1]) - residual(*best), residual(best[0], drag_probe) - residual(*best)],
        axis=1,
    )
    norms = np.linalg.norm(sensitivities, axis=0)
    cosine = float(abs(sensitivities[:, 0] @ sensitivities[:, 1]) / np.prod(norms)) if np.all(norms) else 1.0
    cosine = min(cosine, 1.0)
    status = "fitted"
    if min(norms) / np.sqrt(len(trials)) < 0.1 or cosine > 0.985:
        status = "unidentifiable"
    elif best == (0, 0):
        status = "factory_best"
    else:
        splits = np.cumsum([trial[-1].size for trial in trials])[:-1]
        before = [np.linalg.norm(x) for x in np.split(residual(0, 0), splits)]
        after = [np.linalg.norm(x) for x in np.split(residual(*best), splits)]
        if baseline - candidate < max(0.02, 0.02 * baseline) or any(b <= a for b, a in zip(before, after)):
            status = "no_improvement"
    metrics = dict(
        status=status,
        factory_loss=baseline,
        best_trial_loss=candidate,
        best_delay_ms=float(best[0]),
        best_extra_damping_nm_s_rad=float(best[1]),
        sensitivity_rms=(norms / np.sqrt(len(trials))).tolist(),
        sensitivity_cosine=cosine,
        simulation_count=len(residuals) * len(trials),
        native_feedback_samples=samples,
    )
    return best, metrics


def fit_parameters(robot, training):
    """Fit only the supplied training windows; retain factory values when evidence is weak."""
    selected, counts = _trials(training)
    parameters = factory_parameters()
    diagnostics = {}
    for name, trials in selected.items():
        detail = dict(
            status="insufficient_excitation",
            informative_release_count=counts[name],
            used_releases=[dict(window=trial[0], command_ns=int(trial[1])) for trial in trials],
        )
        if len(trials) >= 2:
            best, metrics = _fit_axis(robot, name, trials)
            detail.update(metrics)
            if detail["status"] == "fitted":
                parameters[name].update(delay_ms=float(best[0]), extra_damping_nm_s_rad=float(best[1]))
        diagnostics[name] = detail
    return parameters, dict(
        by_joint=diagnostics,
        max_trials_per_axis=MAX_TRIALS,
        max_preroll_ms=MAX_PREROLL_NS / MS,
        post_release_ms=POST_NS / MS,
        delay_grid_ms=list(DELAY_GRID_MS),
        damping_grid_nm_s_rad=list(DAMPING_GRID),
        objective="Root mean squared q/dq residual on native board times. "
        "Scales 0.0015 rad and 0.02 rad/s; equal weight per training window.",
        selection="First three distinct isolated windows per axis in input order; "
        "two or more required. Bounded grid with one midpoint refinement.",
    )
