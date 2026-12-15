"""Offline P30W delay ablation. Train without a holdout, then score sealed profiles."""
import argparse
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile

HERE = Path(__file__).resolve().parent
MOTION = HERE.parents[2] / "Tools/p30w_motion"
sys.path.insert(0, str(MOTION))

from calibration_fit import parameter_fingerprint
from calibration_report import evaluate
from calibration_sessions import artifact_key, check_split, inspect_session, read_json, sha
from cross_calibration import frozen_profile, protocol_fingerprint, save, signature, training_windows
from dynamics import model_fingerprint, load_model

SCHEMA = "p30w-synthetic-delay-ablation/v1"
MODES = ("baseline", "hip_fixed", "fine")


@contextmanager
def result_directory(destination, completion_file):
    """Reserve the name exclusively and publish the completion file after every other output."""
    destination.mkdir(mode=0o700, parents=True, exist_ok=False)
    try:
        with tempfile.TemporaryDirectory(dir=destination, prefix=".working-") as temporary:
            stage = Path(temporary)
            yield stage
            if not (stage / completion_file).is_file():
                raise ValueError(f"缺少收尾产物 {completion_file}")
            for file in sorted(stage.iterdir(), key=lambda p: p.name == completion_file):
                file.rename(destination / file.name)
    except Exception as exc:
        save(destination / "failure.json", dict(error=str(exc)))
        raise


def load_source(folder):
    source = inspect_session(folder)
    if source.info["source_kind"] != "synthetic" or source.info["analysis_status"] != "complete":
        raise ValueError("此实验读取带有完整指令窗口的合成录制")
    robot = load_model(read_json(source.root / "session.json")["urdf"])
    if robot.sources["urdf_sha256"] != source.info["urdf_sha256"]:
        raise ValueError("URDF 与采集模型不符")
    return source, robot


def algorithm_fingerprint():
    return artifact_key(dict(refinement=sha(HERE / "refined_fit.py"), original=protocol_fingerprint()))


def train(args):
    from refined_fit import fit_variant

    source, robot = load_source(args.train)
    baseline = frozen_profile(args.baseline, robot, source.info)
    if baseline["training_sessions"] != [source.info]:
        raise ValueError("当前训练数据与基线训练场次的来源或指纹不一致")
    with result_directory(args.out, "manifest.json") as stage:
        (stage / "baseline.json").write_bytes(args.baseline.read_bytes())
        for mode in MODES[1:]:
            excluded = Counter()
            params, diagnostics = fit_variant(robot, training_windows([source], excluded), mode)
            by_joint = diagnostics["by_joint"]
            fitted = [n for n in params if by_joint[n]["status"] == "fitted"]
            confirmed = [n for n in params if by_joint[n]["status"] == "factory_best"]
            if mode == "hip_fixed" and any(params[n] != baseline["parameters"][n] for n in params
                                           if not n.endswith("_hip_joint")):
                raise ValueError("仅固定髋阻尼的实验改变了其余轴的参数")
            if any(params[n]["extra_damping_nm_s_rad"] != 0 for n in params if n.endswith("_hip_joint")):
                raise ValueError("髋轴附加阻尼未固定为原厂值")
            profile = dict(schema=SCHEMA, mode=mode, source_kind="synthetic", device=source.info["device"],
                           urdf_sha256=robot.sources["urdf_sha256"], model_fingerprint=model_fingerprint(robot),
                           protocol_sha256=algorithm_fingerprint(), parent_protocol_sha256=protocol_fingerprint(),
                           training_sessions=[source.info], calibrated_joints=fitted,
                           identified_factory_joints=confirmed, parameters=params,
                           parameter_fingerprint=parameter_fingerprint(params),
                           diagnostics=dict(diagnostics, excluded_windows=dict(excluded)),
                           status="calibrated" if fitted else "factory_confirmed" if confirmed else "factory_only")
            profile["profile_sha256"] = artifact_key(profile)
            save(stage / (mode + ".json"), profile)
            print(f"{mode} 已固定参数，采用了 {len(fitted)} 轴的拟合结果。", flush=True)
        save(stage / "manifest.json", dict(training=source.info["id"],
             files={m: sha(stage / (m + ".json")) for m in MODES}))


def load_frozen(path, mode, robot, source):
    if mode == "baseline":
        return frozen_profile(path, robot, source)
    profile = read_json(path)
    if profile.get("schema") != SCHEMA or profile.get("mode") != mode:
        raise ValueError(f"实验配置类型或名称不符 {mode}")
    check = dict(profile)
    if check.pop("profile_sha256") != artifact_key(check):
        raise ValueError("实验参数文件指纹不一致")
    if (signature(profile) != signature(source) or profile["model_fingerprint"] != model_fingerprint(robot)
            or profile["protocol_sha256"] != algorithm_fingerprint()
            or profile["parameter_fingerprint"] != parameter_fingerprint(profile["parameters"])):
        raise ValueError("实验参数与冻结时的模型、程序或已核验来源不一致")
    return profile


def score(args):
    source, robot = load_source(args.session)
    manifest = read_json(args.profiles / "manifest.json")
    profiles = {}
    for mode in MODES:
        path = args.profiles / (mode + ".json")
        if manifest["files"][mode] != sha(path):
            raise ValueError(f"冻结参数文件指纹不符 {mode}")
        profile = load_frozen(path, mode, robot, source.info)
        check_split(profile["training_sessions"], [source.info])
        profiles[mode] = profile
    with result_directory(args.out, "manifest.json") as stage:
        for mode, profile in profiles.items():
            out = stage / mode
            out.mkdir()
            (out / "profile.json").write_bytes((args.profiles / (mode + ".json")).read_bytes())
            save(out / "split.json", dict(training=profile["training_sessions"], validation=[source.info],
                 profile_sha256=profile["profile_sha256"], frozen=True, excluded_siblings=[]))
            result = evaluate(robot, profile, source.windows(), out)
            if result["status"] != "compared":
                raise ValueError(f"{mode} 对照未完成 {result['status']}")
            print(f"{source.info['id']} {mode} 已评分 {result['window_counts']['calibrated_scored']} 个窗口。", flush=True)
        save(stage / "manifest.json", dict(session=source.info["id"], profiles=manifest["files"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("fit", help="训练输入仅包含原训练场和上次基线")
    fit.add_argument("--train", type=Path, required=True)
    fit.add_argument("--baseline", type=Path, required=True)
    test = sub.add_parser("score", help="从磁盘读取三组冻结参数，验证一场动作")
    test.add_argument("--profiles", type=Path, required=True)
    test.add_argument("--session", type=Path, required=True)
    for command in (fit, test):
        command.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    (train if options.action == "fit" else score)(options)
