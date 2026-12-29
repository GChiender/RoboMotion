"""Read-only, fixed-frequency command versus feedback phases. No time shifts."""

from pathlib import Path
import sys
import numpy as np
from core_v01 import real
from core_v03.settling import Controller
from signals import (
    PAIRS,
    HERE,
    NAMES,
    need,
    recording,
    digest,
    grid,
    equivalent,
    design,
)
from validation import table, read, write, utc
import assess
import native

OUT = HERE / "phase"
FILES = [
    Path(__file__).resolve(),
    HERE / "test_chain.py",
    HERE / "相位与时延.md",
    HERE / "release/index.json",
]


def wrap(x):
    return (x + 180.0) % 360.0 - 180.0


def harmonic(t, x, hz):
    need(
        x.ndim == 2
        and len(t) == len(x)
        and np.isfinite(x).all()
        and np.all(np.diff(t) > 0)
        and np.isfinite(hz)
        and hz > 0,
        "bad phase data",
    )
    a = design(t, hz, 1)
    b, _, rank, _ = np.linalg.lstsq(a, x, rcond=None)
    need(rank == 3, "rank")
    amp = np.hypot(b[1], b[2])
    energy = ((x - x.mean(0)) ** 2).sum(0)
    fit = np.zeros_like(energy)
    valid = (amp > 1.0e-12) & (energy > 1.0e-18)
    fit[valid] = np.clip(
        1.0 - ((x - a @ b) ** 2).sum(0)[valid] / energy[valid], 0.0, 1.0
    )
    phase = wrap(np.degrees(np.angle(b[1] - 1j * b[2])))
    phase[~valid] = np.nan
    return phase, amp, fit


def parts(measured, cmd, state, sim):
    target = wrap(cmd - measured)
    delta = wrap(sim - state)
    remain = wrap(delta - target)
    need(
        abs(wrap(remain - (sim - cmd) + (state - measured))) < 1.0e-7,
        "phase decomposition",
    )
    return tuple(map(float, (target, delta, remain)))


def pool(angles):
    if not len(angles):
        return dict(mean=None, mae=None, R=None)
    z = np.exp(1j * np.deg2rad(angles)).mean()
    return dict(
        mean=float(np.degrees(np.angle(z))) if abs(z) > 1.0e-10 else None,
        mae=float(np.mean(np.abs(angles))),
        R=float(abs(z)),
    )


def analyze(name, version, period, times, signals, hz, age):
    wave = {k: harmonic(times[k], x, hz) for k, x in signals.items()}
    ctx = dict(window=name, version=version, period=period, hz=hz)
    out = []
    for j, axis in enumerate(NAMES):
        data = dict(
            **ctx,
            axis=axis,
            channel="leg" if j < 12 else "wheel",
            state_age_max_ms=float(np.max(age)) * 1.0e-6,
        )
        for kind, (phase, amp, fit) in wave.items():
            data[kind + "_phase_deg"] = (
                float(phase[j]) if np.isfinite(phase[j]) else None
            )
            data[kind + "_amp"] = float(amp[j])
            data[kind + "_r2"] = float(fit[j])
        p = [wave[k][0][j] for k in ("mit", "target", "real", "sim")]
        if np.isfinite(p).all():
            c, m, d = parts(*p)
        else:
            c = m = d = None
        data.update(command=c, feedback=m, residual=d)
        ep = [wave[k][0][j] for k in ("equiv", "target", "real", "sim")]
        if j < 12 and np.isfinite(ep).all():
            c, _, d = parts(*ep)
        else:
            c = d = None
        data.update(equiv_command=c, equiv_residual=d)
        if j >= 12:
            for key in ("equiv_amp", "equiv_r2", "equiv_phase_deg"):
                data[key] = None
        out.append(data)
    summary = []
    for kind in ("leg", "wheel"):
        z = [r for r in out if r["channel"] == kind]
        item = dict(
            **ctx,
            channel=kind,
            axes=len(z),
            identified=sum(r["feedback"] is not None for r in z),
        )
        for col in (
            "command",
            "feedback",
            "residual",
            "equiv_command",
            "equiv_residual",
        ):
            item.update(
                {
                    col + "_" + key: val
                    for key, val in pool(
                        [r[col] for r in z if r[col] is not None]
                    ).items()
                }
            )
        for stream in ("mit", "target", "real", "sim"):
            fit = [r[stream + "_r2"] for r in z]
            item[stream + "_min"] = float(min(fit))
            item[stream + "_median"] = float(np.median(fit))
        summary.append(item)
    return out, summary


def compute():
    rep = read(assess.OUT / "report.json")
    raw = real.checked(real.MEASURED, real.SHA)
    order = [list(raw["joint_names"]).index(n) for n in NAMES]
    rows = []
    groups = []
    for key, names in PAIRS.items():
        d = recording(key)
        first = d["board_ns"][0]
        v = assess.candidate(key)
        dense = native.dense(d, v, Controller)
        for label, (lo, hi) in zip(names.split("-"), d["edges_ns"], strict=True):

            def unshifted(field):
                nt = raw[field + "_board_ns"]
                index = (nt >= lo + 10**9) & (nt < hi - 10**9)
                real.check_clock(nt[index], field)
                real.check_values(raw[field][index], field)
                return nt[index], raw[field][index][:, order]

            ns, s = unshifted("state")
            nt, u = unshifted("target")
            at = real.prior(raw["state_board_ns"], nt)
            age = nt - raw["state_board_ns"][at]
            need(
                age.min() >= 0 and age.max() <= real.MAX_MS["state"] * 1.0e6,
                "stale state",
            )
            state = raw["state"][at][:, order]
            eq = grid(u).copy()
            eq[:, :12] = equivalent(u[:, :12, :6], state[:, :12, 0], state[:, :12, 1])
            hz = next(r["feedback_hz"] for r in rep["native"] if r["label"] == label)
            for tag in ("v02", "v031", "v035"):
                ctrl = native.stored(tag, key) if tag != "v035" else v
                if tag == "v035":
                    sim = native.sample(dense[:, :16], ns - first)
                else:
                    with np.load(
                        HERE / "native" / f"{tag}_{key}.npz", allow_pickle=False
                    ) as stored:
                        np.testing.assert_array_equal(
                            stored[label + "_state_dt_ns"], ns - first
                        )
                        np.testing.assert_array_equal(stored[label + "_state"], grid(s))
                        np.testing.assert_array_equal(
                            stored[label + "_target_dt_ns"], nt - first
                        )
                        sim = stored[label + "_sim"]
                actual = grid(s)
                target = grid(ctrl["mit"][(nt - first) // 20_000_000])
                pinned = next(
                    r
                    for r in rep["native"]
                    if r["version"] == tag and r["label"] == label
                )
                np.testing.assert_allclose(
                    real.rms(sim - actual), pinned["rmse_axes"], atol=1e-12, rtol=1e-12
                )
                for period, a, b in (
                    ("all", lo, hi),
                    ("early", lo, (lo + hi) // 2),
                    ("late", (lo + hi) // 2, hi),
                ):
                    si = (ns >= a) & (ns < b)
                    ti = (nt >= a) & (nt < b)
                    w = dict(
                        real=actual[si],
                        sim=sim[si],
                        mit=grid(u)[ti],
                        target=target[ti],
                        equiv=eq[ti],
                    )
                    times = {
                        k: ((ns[si] if k in ("real", "sim") else nt[ti]) - lo) * 1.0e-9
                        for k in w
                    }
                    info, sums = analyze(label, tag, period, times, w, hz, age[ti])
                    rows.extend(info)
                    groups.extend(sums)
    need(len(rows) == 576 and len(groups) == 72, "missing rows")
    return rows, groups


def main():
    source = {p.name: digest(p) for p in FILES}
    need(not native.verify(), "native integrity")
    assess.evidence(assess.OUT, read(assess.OUT / "index.json")["files"])
    a, b = compute()
    if sys.argv[1:] == ["--save"]:
        OUT.mkdir(exist_ok=False)
        table(OUT / "16轴指令与反馈相位.csv", a)
        table(OUT / "相位分组.csv", b)
        write(OUT / "groups.json", b)
        write(
            OUT / "index.json",
            dict(
                utc=utc(),
                source=source,
                measured=real.SHA,
                files={p.name: digest(p) for p in OUT.iterdir()},
            ),
        )
    info = read(OUT / "index.json")
    need(
        b == read(OUT / "groups.json")
        and source == info["source"]
        and info["measured"] == real.SHA,
        "calculation changed",
    )
    assess.evidence(OUT, info["files"])
    print(len(a), "axis rows", len(b), "groups")
    for r in b:
        if r["period"] == "all" and r["version"] == "v035":
            print(
                r["window"],
                r["channel"],
                r["identified"],
                *[
                    round(r[k], 3) if r[k] is not None else "-"
                    for k in (
                        "command_mean",
                        "feedback_mean",
                        "residual_mae",
                        "equiv_command_mean",
                        "equiv_residual_mae",
                        "command_R",
                        "feedback_R",
                        "mit_median",
                        "real_median",
                        "sim_median",
                    )
                ],
            )


if __name__ == "__main__":
    main()
