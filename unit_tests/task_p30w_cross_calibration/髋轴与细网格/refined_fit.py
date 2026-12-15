"""Offline training-only variants of the P30W isolated-release estimator."""

import numpy as np

import calibration_fit as native


def _neighbors(grid, current):
    i = grid.index(current)
    return [current] + [(current + grid[k]) / 2 for k in (i - 1, i + 1) if 0 <= k < len(grid)]


def _fit_axis(robot, name, trials, mode):
    hip = name.endswith("_hip_joint")
    if mode == "hip_fixed" and not hip:
        return native._fit_axis(robot, name, trials)

    j = native.JOINTS.index(name)
    parameters = native.factory_parameters()
    residuals = {}

    def residual(lag, drag):
        # Match calibration_fit._fit_axis on native timestamps and equal weight per release.
        pair = (lag, drag)
        if pair not in residuals:
            parameters[name].update(delay_ms=float(lag), extra_damping_nm_s_rad=float(drag))
            errors = []
            for _, _, args, stamps, observed in trials:
                sim = native.simulate(robot, *args, parameters=parameters)
                x = sim["t_ns"] - args[0]
                predicted = np.stack([np.interp(stamps, x, sim[k][:, j]) for k in ("q", "dq")], axis=1)
                errors.append(((predicted - observed) / native.FLOOR / np.sqrt(2 * len(stamps))).ravel())
            residuals[pair] = np.concatenate(errors)
        return residuals[pair]

    count_scale = np.sqrt(len(trials))

    def loss(pair):
        return float(np.linalg.norm(residual(*pair)) / count_scale)

    if mode == "hip_fixed":
        coarse = min(native.DELAY_GRID_MS, key=lambda lag: loss((lag, 0)))
        candidates = [(lag, 0) for lag in _neighbors(native.DELAY_GRID_MS, coarse)]
    elif hip:
        candidates = [(lag, 0) for lag in range(native.MAX_DELAY_MS + 1)]
    else:
        candidates = []
        for lag in range(native.MAX_DELAY_MS + 1):
            drag = min(native.DAMPING_GRID, key=lambda value: loss((lag, value)))
            candidates.extend((lag, d) for d in _neighbors(native.DAMPING_GRID, drag))
    best = min(candidates, key=loss)
    lag, drag = best
    baseline, candidate = loss((0, 0)), loss(best)
    lag_probe = lag + (2 if lag <= native.MAX_DELAY_MS - 2 else -2)
    directions = [residual(lag_probe, drag) - residual(*best)]
    cosine = None
    if not hip:
        drag_probe = drag + (0.125 if drag <= native.MAX_EXTRA_DAMPING - 0.125 else -0.125)
        directions.append(residual(lag, drag_probe) - residual(*best))
    sensitivities = np.stack(directions, axis=1)
    norms = np.linalg.norm(sensitivities, axis=0)
    if not hip:
        cosine = float(abs(sensitivities[:, 0] @ sensitivities[:, 1]) / np.prod(norms)) if np.all(norms) else 1.0
        cosine = min(cosine, 1.0)
    split = np.cumsum([trial[-1].size for trial in trials])[:-1]
    before = [float(np.linalg.norm(r)) for r in np.split(residual(0, 0), split)]
    after = [float(np.linalg.norm(r)) for r in np.split(residual(*best), split)]
    if min(norms) / count_scale < 0.1 or (cosine is not None and cosine > 0.985):
        status = "unidentifiable"
    elif best == (0, 0):
        status = "factory_best"
    elif baseline - candidate < max(0.02, 0.02 * baseline) or any(b <= a for b, a in zip(before, after)):
        status = "no_improvement"
    else:
        status = "fitted"
    return best, dict(
        status=status, factory_loss=baseline, best_trial_loss=candidate,
        best_delay_ms=float(lag), best_extra_damping_nm_s_rad=float(drag),
        sensitivity_rms=(norms / count_scale).tolist(), sensitivity_cosine=cosine,
        factory_loss_by_release=before, candidate_loss_by_release=after,
        simulation_count=len(residuals) * len(trials),
        native_feedback_samples=sum(len(trial[-1]) for trial in trials),
    )


def fit_variant(robot, training, mode):
    """Return native-format parameters and diagnostics, using only the provided training iterator."""
    if mode not in ("hip_fixed", "fine"):
        raise ValueError(f"Unknown fitting mode {mode!r}")
    selected, counts = native._trials(training)
    parameters = native.factory_parameters()
    diagnostics = {}
    for name, trials in selected.items():
        hip = name.endswith("_hip_joint")
        detail = dict(
            status="insufficient_excitation", informative_release_count=counts[name],
            used_releases=[dict(window=trial[0], command_ns=int(trial[1])) for trial in trials],
            damping_source="original_model_dof_damping" if hip else "original_model_plus_fitted_extra",
            fixed_extra_damping_nm_s_rad=0.0 if hip else None,
            sensitivity_parameters=["delay_ms"] if hip else ["delay_ms", "extra_damping_nm_s_rad"],
        )
        if len(trials) >= 2:
            best, metrics = _fit_axis(robot, name, trials, mode)
            detail.update(metrics)
            if detail["status"] == "fitted":
                parameters[name].update(delay_ms=float(best[0]), extra_damping_nm_s_rad=float(best[1]))
        diagnostics[name] = detail
    return parameters, dict(
        mode=mode, by_joint=diagnostics, parameter_fingerprint=native.parameter_fingerprint(parameters),
        max_trials_per_axis=native.MAX_TRIALS, max_preroll_ms=native.MAX_PREROLL_NS / native.MS,
        post_release_ms=native.POST_NS / native.MS,
        delay_grid_ms=list(range(native.MAX_DELAY_MS + 1) if mode == "fine" else native.DELAY_GRID_MS),
        damping_grid_nm_s_rad=list(native.DAMPING_GRID),
        hip_damping_grid_nm_s_rad=[0.0],
        delay_refinement="none" if mode == "fine" else "bounded neighboring midpoints around coarse winner",
        damping_refinement=(
            "per integer delay, bounded neighboring midpoints around its best native damping"
            if mode == "fine" else "native refinement for non-hip joints"
        ),
        sensitivity_probe_magnitude=dict(delay_ms=2, extra_damping_nm_s_rad=0.125),
        sensitivity_min_rms=0.1, max_two_parameter_cosine=0.985,
        objective="Root mean squared q/dq residual on native board times. "
                  "Scales 0.0015 rad and 0.02 rad/s; equal weight per training window.",
        selection="First three distinct isolated windows per axis in input order; two or more required.",
    )
