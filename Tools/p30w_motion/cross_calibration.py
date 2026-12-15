"""Fit actuator parameters from past recordings and replay an independent P30W session."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile

from calibration_fit import fit_parameters, parameter_fingerprint, prepare_window
from calibration_report import evaluate
from calibration_sessions import artifact_key, check_split, inspect_session, read_json, sha
from dynamics import IneligibleWindow, load_model, model_fingerprint

SCHEMA = "p30w-cross-calibration/v1"
FINE_SCHEMA = "p30w-fixed-hip-1ms/v1"
BUNDLE_SCHEMA = "p30w-motion-profile-pair/v1"


def save(path, content):
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def protocol_fingerprint():
    here = Path(__file__).resolve().parent
    sources = ("calibration_fit.py", "joint_response.py", "dynamics_score.py", "calibration_report.py")
    return artifact_key({name: sha(here / name) for name in sources})


def refined_protocol_fingerprint():
    return artifact_key({"legacy_protocol": protocol_fingerprint(),
                         "refined_fit": sha(Path(__file__).with_name("calibration_refined.py"))})


def signature(info):
    return tuple(info[k] for k in ("source_kind", "device", "urdf_sha256"))


def previous_sessions(current):
    """Search the capture series only. Never infer hardware identity for external endpoints."""
    accepted, excluded = [], []
    info = current.info
    if info["source_kind"] != "real" or not info["start_unix_ns"]:
        return accepted, excluded
    for manifest in sorted(current.root.parent.glob("*/session.json")):
        folder = manifest.parent.resolve()
        if folder == current.root:
            continue
        try:
            meta = read_json(manifest)
            if meta.get("capture_only"):
                continue
            start = meta.get("host_unix_ns")
            if not start or start >= info["start_unix_ns"]:
                continue
            if (meta.get("source_kind", "real" if meta.get("transport") == "pinned_ssh" else "external"),
                    meta.get("device"), meta.get("urdf_sha256")) != signature(info):
                continue
            candidate = inspect_session(folder)
            if candidate.info["analysis_status"] != "complete":
                raise ValueError("缺少完整且有指令变化的分析")
            check_split([s.info for s in accepted] + [candidate.info], [info])
            accepted.append(candidate)
        except (OSError, ValueError, KeyError) as exc:
            excluded.append(dict(path=str(folder), reason=str(exc)))
    return sorted(accepted, key=lambda s: (s.info["start_unix_ns"], s.info["id"])), excluded


def training_windows(sources, excluded):
    for source in sources:
        for row in source.windows("train"):
            event = row["event"]
            if row["window"] is None or not event["changes"]:
                excluded[row.get("reason") or "no_command_changes"] += 1
                continue
            try:
                prepared = prepare_window(row["window"])
            except IneligibleWindow as exc:
                excluded[str(exc)] += 1
                continue
            except (KeyError, IndexError, TypeError, ValueError) as exc:
                excluded[f"invalid_window: {type(exc).__name__}: {exc}"] += 1
                continue
            yield f"{source.info['id']}/{event['id']}", event, prepared


def fit_profile(robot, train, source, *, refined=False):
    fitter = fit_parameters
    if refined:
        from calibration_refined import fit_parameters as fitter

    excluded = Counter()
    parameters, diagnostics = fitter(robot, training_windows(train, excluded))
    by_joint = diagnostics["by_joint"]
    fitted = [j for j in parameters if by_joint[j]["status"] == "fitted"]
    confirmed = [j for j in parameters if by_joint[j]["status"] == "factory_best"]
    diag = dict(diagnostics, excluded_windows=dict(excluded))
    profile = dict(
        schema=FINE_SCHEMA if refined else SCHEMA, source_kind=source["source_kind"], device=source["device"],
        urdf_sha256=source["urdf_sha256"], model_fingerprint=model_fingerprint(robot),
        parameter_fingerprint=parameter_fingerprint(parameters),
        protocol_sha256=refined_protocol_fingerprint() if refined else protocol_fingerprint(),
        parameters=parameters,
        diagnostics=diag, training_sessions=[s.info for s in train],
        calibrated_joints=fitted,
        identified_factory_joints=confirmed,
        status="calibrated" if fitted else "factory_confirmed" if confirmed else "factory_only",
    )
    profile["profile_sha256"] = artifact_key(profile)
    return profile


def check_profile(profile, robot, source, schema):
    if not isinstance(profile, dict) or profile.get("schema") != schema:
        raise ValueError("未知的标定文件格式")
    if profile.get("profile_sha256") != artifact_key({k: v for k, v in profile.items() if k != "profile_sha256"}):
        raise ValueError("标定文件指纹已变化")
    if signature(profile) != signature(source):
        raise ValueError("标定文件与当前数据的来源、设备或 URDF 不匹配")
    if profile["model_fingerprint"] != model_fingerprint(robot):
        raise ValueError("标定时的动力学模型、求解器或程序指纹与当前不一致")
    if profile.get("protocol_sha256") != (refined_protocol_fingerprint() if schema == FINE_SCHEMA else protocol_fingerprint()):
        raise ValueError("标定、起点检测或误差评分程序与冻结版本不符")
    if profile["parameter_fingerprint"] != parameter_fingerprint(profile["parameters"]):
        raise ValueError("冻结参数指纹不符")
    return profile


def frozen_profile(path, robot, source):
    """Original single-profile entry used by v1 analysis programs."""
    return check_profile(read_json(path), robot, source, SCHEMA)


def make_bundle(legacy, refined):
    bundle = dict(schema=BUNDLE_SCHEMA, legacy=legacy, refined=refined)
    bundle["bundle_sha256"] = artifact_key(bundle)
    return bundle


def read_profiles(path, robot, source):
    blob = read_json(path)
    if not isinstance(blob, dict):
        raise ValueError("无效的标定文件")
    if blob.get("schema") == SCHEMA:
        return check_profile(blob, robot, source, SCHEMA), None
    if blob.get("schema") != BUNDLE_SCHEMA:
        raise ValueError("请指定双方案 profiles.json 或已有旧版 profile.json")
    if blob.get("bundle_sha256") != artifact_key({k:v for k,v in blob.items() if k != "bundle_sha256"}):
        raise ValueError("双方案文件指纹已变化")
    legacy = check_profile(blob["legacy"], robot, source, SCHEMA)
    refined = check_profile(blob["refined"], robot, source, FINE_SCHEMA)
    if legacy["training_sessions"] != refined["training_sessions"]:
        raise ValueError("两套参数的训练场次不同，无法公平对照")
    return legacy, refined


def run(args):
    out = args.out.expanduser().resolve()
    if out.exists():
        raise FileExistsError(f"输出已存在，请选择新目录 {out}")
    holdout = [inspect_session(p) for p in args.holdout]
    info = [s.info for s in holdout]
    robot = load_model(args.urdf)
    if any(v["urdf_sha256"] != robot.sources["urdf_sha256"] for v in info):
        raise ValueError("验证录制与所选 URDF 指纹不符")
    excluded = []
    if args.profile:
        profile, refined = read_profiles(args.profile, robot, info[0])
        check_split(profile["training_sessions"], info)
    else:
        if args.prior_siblings:
            train, excluded = previous_sessions(holdout[0])
        else:
            train = [inspect_session(p) for p in args.train]
        check_split([s.info for s in train], info)
        print(f"使用 {len(train)} 个独立训练场次，正在拟合原方案与固定髋阻尼的 1 ms 方案。", flush=True)
        profile = fit_profile(robot, train, info[0])
        refined = fit_profile(robot, train, info[0], refined=True)

    from field_report import publish

    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(prefix=".writing-", dir=out) as temporary:
            stage = Path(temporary)
            save(stage / "profile.json", profile)
            save(stage / "split.json", dict(training=profile["training_sessions"], validation=info,
                 profile_sha256=profile["profile_sha256"], frozen=bool(args.profile), excluded_siblings=excluded))
            report = evaluate(robot, profile, (row for s in holdout for row in s.windows()), stage)
            reports = [report]
            if refined is not None:
                fine_dir = stage / "refined"
                fine_dir.mkdir()
                save(fine_dir / "profile.json", refined)
                save(stage / "profiles.json", make_bundle(profile, refined))
                reports.append(evaluate(robot, refined, (row for s in holdout for row in s.windows()), fine_dir))
            publish(stage, holdout, profile, refined)
            # report.json is published last; its presence marks a fully written result set.
            for file in sorted(stage.iterdir(), key=lambda p: p.name == "report.json"):
                file.rename(out / file.name)
    except Exception as exc:
        save(out / "failure.json", dict(error=str(exc)))
        raise

    print(f"留出场次有 {report['release_count']} 个关节指令边沿。16 轴现场报告已保存到 {out / '现场报告.md'}", flush=True)
    return 2 if any(r["status"] == "partial_failure" for r in reports) else 0


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--train", type=Path, action="append", default=[])
    p.add_argument("--holdout", type=Path, action="append", default=[])
    p.add_argument("--check-for-record", choices=("real","external"))
    p.add_argument("--device")
    p.add_argument("--profile", type=Path)
    p.add_argument("--prior-siblings", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--urdf", type=Path, required=True)
    args = p.parse_args()
    if not args.check_for_record and (not args.out or not args.holdout):
        p.error("请提供验证场次和新输出目录")
    if sum(map(bool, (args.profile, args.train, args.prior_siblings))) != 1:
        p.error("指定独立的训练场次、冻结参数或先前场次目录")
    try:
        if args.check_for_record:
            if not args.profile or not args.device:
                p.error("预检需要冻结文件和采集设备标识")
            robot = load_model(args.urdf)
            read_profiles(args.profile, robot, dict(source_kind=args.check_for_record, device=args.device,
                                                    urdf_sha256=robot.sources["urdf_sha256"]))
            sys.exit(0)
        sys.exit(run(args))
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        sys.exit(f"标定或验证未完成：{exc}")
