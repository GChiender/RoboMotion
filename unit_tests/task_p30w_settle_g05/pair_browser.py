"""Compare the frozen two-leg controller with one historical version per example, offline."""

from hashlib import sha256
from pathlib import Path
import argparse, json
import numpy as np
from review import BASE, ROOT, check, close, rows, load_trace
from route_probe import coverage, compare_origin
from offline_turn import EXAMPLES, REPRODUCE, parse, evaluate
from driver_witness import rates
from queue_witness import checks
from guard_review import ident
from heading_repeat import verify_row
from measure import tl

BASELINE = "--tail10"
ablation = {k: BASELINE for k in EXAMPLES}
ablation.update(
    advance="--sustained", midturn="--refined", rebound="--refined", spring="--guarded"
)
BANK = BASE / "paired-examples"
PAGE = ROOT / "短停换向轨迹.html"


def signed_peak(a):
    raw = np.asarray(a).reshape(-1, 40)
    return raw[np.arange(len(raw)), np.abs(raw).argmax(axis=1)]


def confirm_wheel_failure(d, r):
    """Audit a known, failed historical baseline without dropping its clipped wheel command."""
    from route_probe import SAMPLES, stride, metrics
    from stand_guard import problems, inspect_tail

    n, j = int(d["off"]), int(d["start"])
    end = n + 200
    check(
        int(r["wheel"]) > 0
        and int(r["failed"]) == 1
        and int(r["extended_failed"]) == 1
        and problems(r),
        "not a recorded failure",
    )
    for k, shape in SAMPLES.items():
        check(
            d[k].shape == ((n + 500) * stride(k), *shape) and np.isfinite(d[k]).all(), k
        )
    check(
        not d["request"][n:].any()
        and not d["reference"][n:].any()
        and d["request"][n - 1] != 0
        and np.min(d["normal"]) >= 0
        and not d["clips"].any(),
        "invalid failure trace",
    )
    w = abs(d["mit"][:end, 12:, 1])
    check(
        np.sum(w >= 15) == int(r["wheel"])
        and w.max() == float(r["final_peak"])
        and w.max() >= 15
        and np.max(abs(d["pre"])) < 15,
        "lost saturation",
    )
    close(d["body"][29:-11:40, 3:6], d["gyro"][1:], "gyro mismatch")
    for f, v in [
        ("prior_sha", d["mit"][:j]),
        ("mit_hash", d["mit"][:end]),
        ("packet_hash", d["packet"]),
        ("request_sha", d["request"][:end]),
    ]:
        check(sha256(v.tobytes()).hexdigest() == r[f], "failure fingerprint")
    for f, v in inspect_tail(d, float(r["target_deg"])).items():
        check(str(v) == r[f], f)
    for index, flag in [(75, "short_quiet"), (200, "quiet500"), (500, "late_still")]:
        m = metrics(d, n, index, np.radians(float(r["target_deg"])))
        check(int(m["quiet"]) == int(r[flag]), flag)


def reduce_trace(row, d):
    z, j, k = map(lambda f: int(d[f]), ["off", "start", "waypoint"])
    if int(row["wheel"]):
        confirm_wheel_failure(d, row)
    else:
        coverage(d, z, 500)
    check(0 < k < j < z and j - k == int(row["g"]), "gap")
    check(
        len(d["packet"]) == 4 * z
        and sha256(d["packet"].tobytes()).hexdigest() == row["packet_hash"],
        "sensor sequence",
    )
    yaw = np.degrees(np.unwrap(d["yaw"] - d["yaw"][0]))
    x = np.linalg.norm(d["pos"][:, :2] - d["pos"][j, :2], axis=1)
    err = yaw - float(row["target_deg"])
    w = signed_peak(d["body"][:, 5])
    h = signed_peak(rates(d))
    f = d["normal"][:, 2]
    peak = f.reshape(-1, 40).max(axis=1)
    avg = np.convolve(f, np.ones(40) * 0.025, "valid")
    box = np.pad(avg, (39, 0), constant_values=-np.inf).reshape(-1, 40).max(axis=1)
    ext = d["normal"].max(axis=1).reshape(-1, 40).max(axis=1)
    end = z + 200
    close(
        [
            np.abs(w[:end]).max(),
            np.abs(h[:end]).max(),
            box[:end].max(),
            peak[:end].max(),
            ext[:end].max(),
            yaw[z],
            x[j:end].max(),
            yaw[k] - float(row["first_goal"]),
            *[np.median(err[z + n - 25 : z + n]) for n in (75, 200, 500)],
        ],
        [
            float(row[f])
            for f in (
                "cycle_wz",
                "cycle_psi_dot",
                "cycle_rl_20n",
                "cycle_rl_n",
                "cycle_all_n",
                "release_deg",
                "max_xy",
                "first_error",
                "short_error",
                "error",
                "late_error",
            )
        ],
        "raw trace mismatch",
    )
    trial = {
        k: np.round(a, 6).tolist()
        for k, a in dict(
            err=err,
            x=100 * x,
            w=w,
            h=h,
            load=peak,
            box=box,
            main=ext,
            req=d["request"],
            accept=d["accepted"],
            wheel=np.max(np.abs(d["mit"][:, 12:, 1]), axis=1),
        ).items()
    }
    check(
        all(len(v) == z + 500 and np.isfinite(v).all() for v in trial.values()),
        "plot coverage",
    )
    return dict(
        **trial,
        waypoint=k,
        start=j,
        zero=z,
        late=float(row["late_error"]),
        short=float(row["short_error"]),
        four=float(row["error"]),
        vmax=max(abs(w)),
        hmax=max(abs(h)),
        maxload=max(peak),
        maxbox=max(box[:end]),
        maxxy=max(x[j:end]) * 100,
    )


def run_pair(name):
    out = []
    for how in (ablation[name], "--planned"):
        a, raw = evaluate(parse(["--example", name, how]))
        check(
            not a["hardware"] and not a["training"] and a["zero_observation_s"] == 10,
            "only offline",
        )
        out.append((a, raw[0]))
    return out


def compare_one(name, refs=None):
    pair = run_pair(name) if refs is None else refs
    check(len(pair) == 2 and name in EXAMPLES, "invalid example")
    compare_origin(pair[0][1], pair[1][1])
    metrics = []
    dset = []
    for (a, d), rule in zip(pair, (ablation[name], "--planned"), strict=True):
        check(
            not a["hardware"]
            and not a["training"]
            and a["zero_observation_s"] == 10
            and a["task"] == name
            and a["delay"] == REPRODUCE.get(name, "nominal")
            and a["brake_rule"] == parse(["--example", name, rule]).rule
            and a["imu_hz"] == 200
            and a["controller_hz"] == 50
            and a["mu"] == EXAMPLES[name][1],
            "metadata mismatch",
        )
        item = a["records"][0]
        r = item["metrics"]
        check(
            ident(dict(r, label=a["delay"])) == (a["delay"], EXAMPLES[name]),
            "example changed",
        )
        check(
            a["all_pass"] == item["passed"]
            and item["gap_ms"] == 20 * (int(d["start"]) - int(d["waypoint"])),
            "result",
        )
        raw = dict(
            {f: str(v) for f, v in r.items()},
            label=a["delay"],
            extended_failed=str(int(not item["passed"])),
        )
        if int(raw["wheel"]):
            check(
                rule != "--planned" and not item["passed"],
                "candidate cannot qualify with a wheel at limit",
            )
        else:
            checks(d, raw)
        metrics.append(r)
        dset.append(
            dict(
                **reduce_trace(raw, d),
                ok=item["passed"],
                wheel_hits=int(raw["wheel"]),
                unsettled=not all(
                    int(raw[q]) for q in ("short_quiet", "quiet500", "late_still")
                ),
            )
        )
    before, after = metrics
    check(
        all(
            after[f] == before[f]
            for f in (
                "target_deg",
                "first_goal",
                "last_goal",
                "gap_turn",
                "prior_sha",
                "first_error",
                "first_s",
            )
        ),
        "different input",
    )
    return dict(
        name=name,
        previous=ablation[name],
        delay=pair[1][0]["delay"],
        mu=EXAMPLES[name][1],
        first=after["first_goal"],
        second=after["last_goal"],
        target=after["target_deg"],
        prefix=after["prior_sha"],
        prior=dset[0],
        current=dset[1],
    )


def record():
    BANK.mkdir(exist_ok=True)
    for name in EXAMPLES:
        dest = BANK / name
        if not dest.exists():
            pair = run_pair(name)
            r = compare_one(name, pair)
            dest.mkdir()
            for (a, d), part in zip(pair, ("prior", "current"), strict=True):
                tl.dump(dest / (part + ".json"), a)
                with (dest / (part + ".npz")).open("xb") as f:
                    np.savez_compressed(f, **d)
        else:
            r = compare_one(name, load_pair(name))
        print(
            name,
            *[(r[k]["ok"], round(r[k]["late"], 5)) for k in ("prior", "current")],
            flush=True,
        )


def load_pair(name):
    check(name in ablation, "unknown input")
    return [
        (
            json.loads((BANK / name / (k + ".json")).read_text()),
            load_trace(BANK / name / (k + ".npz")),
        )
        for k in ("prior", "current")
    ]


def payload(lookup=None):
    out = {}
    for name in EXAMPLES:
        items = load_pair(name)
        v = compare_one(name, items)
        if lookup is not None:
            r = lookup[(v["delay"], EXAMPLES[name])]
            m = items[1][0]["records"][0]["metrics"]
            verify_row({f: r[f] for f in m}, m)
            check(
                v["current"]["ok"] == (int(r["extended_failed"]) == 0),
                "reference score",
            )
        out[name] = v
    return out


def compose():
    body = json.dumps(
        payload(), allow_nan=False, ensure_ascii=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    return (ROOT / "pair.template.html").read_text().replace("%%PAIRS%%", body)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--record", action="store_true")
    group.add_argument("--check", action="store_true")
    group.add_argument("--write", action="store_true")
    group.add_argument("--preview", type=Path)
    args = p.parse_args()
    if args.record:
        record()
    elif args.check:
        check(compose() == PAGE.read_text(), "report mismatch")
    else:
        dest = PAGE if args.write else args.preview
        value = compose()
        with dest.open("x") as f:
            f.write(value)
        print(len(value))
