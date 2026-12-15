"""Identify isolated release delay on a 1 ms grid and additional non-hip viscosity."""

import numpy as np

import calibration_fit as native


DELAY_GRID_MS = range(native.MAX_DELAY_MS + 1)
DELAY_PROBE_MS = 2
DAMPING_PROBE = 0.125
MIN_SENSITIVITY = 0.1
MAX_COSINE = 0.985


def _fit_axis(robot, name, trials):
    hip = name.endswith("_hip_joint")
    joint = native.JOINTS.index(name)
    parameters = native.factory_parameters()
    residuals = {}
    count_scale = np.sqrt(len(trials))

    def residual(delay, drag):
        pair = (delay, drag)
        if pair not in residuals:
            parameters[name].update(delay_ms=float(delay), extra_damping_nm_s_rad=float(drag))
            errors = []
            for _, _, args, stamps, observed in trials:
                sim = native.simulate(robot, *args, parameters=parameters)
                times = sim["t_ns"] - args[0]
                predicted = np.stack([np.interp(stamps, times, sim[k][:, joint]) for k in ("q", "dq")], axis=1)
                # Each release carries equal weight regardless of the number of native board samples.
                errors.append(((predicted - observed) / native.FLOOR / np.sqrt(2 * len(stamps))).ravel())
            residuals[pair] = np.concatenate(errors)
        return residuals[pair]

    def loss(pair):
        return float(np.linalg.norm(residual(*pair)) / count_scale)

    candidates = []
    for delay in DELAY_GRID_MS:
        if hip:
            candidates.append((delay, 0))
        else:
            grid = native.DAMPING_GRID
            drag = min(grid, key=lambda value: loss((delay, value)))
            candidates.append((delay, drag))
            index = grid.index(drag)
            for neighbor in (index - 1, index + 1):
                if 0 <= neighbor < len(grid):
                    candidates.append((delay, (drag + grid[neighbor]) / 2))

    best = min(candidates, key=loss)
    lag, drag = best
    baseline, candidate = loss((0, 0)), loss(best)
    lag_probe = lag + (DELAY_PROBE_MS if lag <= native.MAX_DELAY_MS - DELAY_PROBE_MS else -DELAY_PROBE_MS)
    directions = [residual(lag_probe, drag) - residual(*best)]
    if not hip:
        drag_probe = drag + (DAMPING_PROBE if drag <= native.MAX_EXTRA_DAMPING - DAMPING_PROBE else -DAMPING_PROBE)
        directions.append(residual(lag, drag_probe) - residual(*best))
    sensitivities = np.stack(directions, axis=1)
    norms = np.linalg.norm(sensitivities, axis=0)
    cosine = None
    if not hip:
        cosine = float(abs(sensitivities[:, 0] @ sensitivities[:, 1]) / np.prod(norms)) if np.all(norms) else 1.0
        cosine = min(cosine, 1.0)

    splits = np.cumsum([trial[-1].size for trial in trials])[:-1]
    before = [float(np.linalg.norm(r)) for r in np.split(residual(0, 0), splits)]
    after = [float(np.linalg.norm(r)) for r in np.split(residual(*best), splits)]
    if min(norms) / count_scale < MIN_SENSITIVITY or (cosine is not None and cosine > MAX_COSINE):
        status = "unidentifiable"
    elif best == (0, 0):
        status = "factory_best"
    elif baseline - candidate < max(0.02, 0.02 * baseline) or any(b <= a for b, a in zip(before, after)):
        status = "no_improvement"
    else:
        status = "fitted"
    return best, dict(
        status=status,
        factory_loss=baseline,
        best_trial_loss=candidate,
        best_delay_ms=float(lag),
        best_extra_damping_nm_s_rad=float(drag),
        sensitivity_rms=(norms / count_scale).tolist(),
        sensitivity_cosine=cosine,
        factory_loss_by_release=before,
        candidate_loss_by_release=after,
        simulation_count=len(residuals) * len(trials),
        native_feedback_samples=sum(len(trial[-1]) for trial in trials),
    )


def fit_parameters(robot, training):
    """Return parameters and diagnostics from the supplied training windows, with factory fallback."""
    selected, counts = native._trials(training)
    parameters = native.factory_parameters()
    diagnostics = {}
    for name, trials in selected.items():
        hip = name.endswith("_hip_joint")
        detail = dict(
            status="insufficient_excitation",
            informative_release_count=counts[name],
            used_releases=[dict(window=trial[0], command_ns=int(trial[1])) for trial in trials],
            damping_source="original_model_dof_damping" if hip else "original_model_plus_fitted_extra",
            fixed_extra_damping_nm_s_rad=0.0 if hip else None,
            sensitivity_parameters=["delay_ms"] if hip else ["delay_ms", "extra_damping_nm_s_rad"],
        )
        if len(trials) >= 2:
            best, metrics = _fit_axis(robot, name, trials)
            detail.update(metrics)
            if detail["status"] == "fitted":
                parameters[name].update(delay_ms=float(best[0]), extra_damping_nm_s_rad=float(best[1]))
        diagnostics[name] = detail
    return parameters, dict(
        mode="fine",
        by_joint=diagnostics,
        parameter_fingerprint=native.parameter_fingerprint(parameters),
        max_trials_per_axis=native.MAX_TRIALS,
        max_preroll_ms=native.MAX_PREROLL_NS / native.MS,
        post_release_ms=native.POST_NS / native.MS,
        delay_grid_ms=list(DELAY_GRID_MS),
        damping_grid_nm_s_rad=list(native.DAMPING_GRID),
        hip_damping_grid_nm_s_rad=[0.0],
        delay_refinement="none",
        damping_refinement="per integer delay, bounded neighboring midpoints around its best native damping",
        sensitivity_probe_magnitude=dict(delay_ms=DELAY_PROBE_MS, extra_damping_nm_s_rad=DAMPING_PROBE),
        sensitivity_min_rms=MIN_SENSITIVITY,
        max_two_parameter_cosine=MAX_COSINE,
        objective="Root mean squared q/dq residual on native board times. "
                  "Scales 0.0015 rad and 0.02 rad/s; equal weight per training window.",
        selection="First three distinct isolated windows per axis in input order; two or more required.",
    )
