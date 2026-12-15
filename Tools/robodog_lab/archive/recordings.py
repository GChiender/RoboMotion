"""Read-only, content-pinned inventory for the six reviewed P30W recording trees."""
from datetime import datetime
import hashlib
import os
from pathlib import Path
import re
import stat
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[3] / "实验"
BOARD = "P30W_can3_相机_20261210T055907Z"
RETEST = "P30W_复测_20261210T064009Z"
AUTO = "P30W_自动入库_20261210T070552Z"
EARLY = "轮式P30实机_20261210T053712Z"
CAMERAS = ("P30W_LatentOS_全相机_20261209_230703", "P30W_LatentOS_双相机_20261209_230403")
# First received telemetry or first camera reception day, independent of copy times.
START = {BOARD: 1796882820011792718, RETEST: 1796884840848190335,
         AUTO: 1796886358566481902, EARLY: 1796881447346670253}
PMU_FIRST = 1794826978444954734  # sample_time_ns in first pmu_battery record

SEGMENT = r"(?:channels\.json|(?:decoded|telemetry)\.jsonl\.gz|(?:imu|joint_state|joint_target|velocity)\.csv|last-values\.json|summary\.json|readback\.log|state\.npz)"
TELEMETRY = rf"telemetry/(?:summary\.json|[0-9]{{6}}/{SEGMENT})"
CAN = r"(?:can-[0-9]+\.log\.gz|events\.jsonl|summary\.json|warnings\.log)"
VIDEO = r"(?:(?:capture|summary)\.json|video[02]/(?:[0-9]{7}\.(?:mjpg|jsonl)|events\.log))"
COMBINED = r"(?:全量联采验收|手动停止验收|重连验收|采集_20261209_223702)"
ARCHIVE = r"(?:j[0-9]{3}|续传|p)"
IMAGE = {
    BOARD: [rf"{COMBINED}/(?:video/{VIDEO}|camera_stream\.log)",
            rf"双相机验收/{VIDEO}", r"相机/(?:video[02]\.(?:jpg|mjpg|log)|直读核验\.log)",
            r"实机验收_061239/(?:video[02]\.jpg|camera_errors\.log|cameras\.txt)",
            r"camera-(?:formats|board)\.txt"],
    RETEST: [rf"复采/(?:video/{VIDEO}|video\.log)",
             r"(?:既有150秒/)?(?:video[02]_100\.jpg|双相机核验\.json)"],
    **{batch: [r"capture\.json", r"devices\.txt", r"video[02]/0[123]\.jpg"] for batch in CAMERAS},
}
STREAM = rf"(?:{TELEMETRY}|can/{CAN}|(?:stream|telemetry|events|can_stream|can)\.log|timeline\.txt)"
CONTROL = {
    AUTO: [STREAM],
    EARLY: [rf"(?:repeat/)?{SEGMENT}", r"can-samples\.txt|核验\.json"],
    BOARD: [
        r"recorder-(?:cutoff|index)\.txt|长时验收\.err",
        rf"{COMBINED}/{STREAM}", rf"CAN分段验收/{CAN}",
        rf"长时验收/(?:summary\.json|[0-9]{{6}}/{SEGMENT})",
        rf"新采集/(?:(?:repeat/)?{SEGMENT}|解码\.log)",
        rf"实机验收_061239/(?:{SEGMENT}|can\.txt\.gz|(?:can_errors|decode|subscribe)\.log|(?:start|end)\.txt)",
        rf"历史记录/(?:{ARCHIVE}\.(?:files|tar\.zst)|audit/{ARCHIVE}\.json|lists/{ARCHIVE}|文件索引\.txt|汇总\.json|补采清单|(?:补采|fetch|pmu-refresh)\.log)",
        r"训练数据/(?:samples/[A-D]\.npz|policy_order\.json|字段说明\.txt|历史回放/(?:j000_204655\.npz|使用说明\.txt))",
        r"总线核验/(?:can-summary\.json|四段比对\.json|原始帧分析\.txt|诊断结论\.txt)",
        r"(?:历次电机故障|电机故障与电池对时|长时核验)\.json|(?:motor_check|长时核验|长时验收|历史核验)\.log",
        r"can-(?:more|raw)\.txt\.gz|can3-recheck\.(?:err|log\.gz)",
    ],
    RETEST: [
        rf"复采/{STREAM}", rf"既有150秒/{TELEMETRY}",
        r"(?:既有150秒/)?通信/(?:异常帧明细\.json|异常帧核验\.txt|clock\.jsonl)",
        r"对齐/(?:(?:复采|既有150秒)\.(?:jsonl\.gz|npz)|(?:复采|既有150秒)_mask\.npz|(?:核验|质量标记)\.json|转换\.log)",
        r"运动筛查/(?:(?:133457|133512|P30W_motion_13029)\.npz|筛查索引\.tsv|筛查统计\.json|使用说明\.txt|partial/(?:j[0-9]{3}|续传)\.tsv)",
        r"(?:时延核验|联采核验)\.json",
    ],
}


def local_day(ns: int) -> str:
    return datetime.fromtimestamp(ns // 10**9, ZoneInfo("America/Los_Angeles")).date().isoformat()


def classify(batch: str, path: str) -> str | None:
    for kind, allow in (("图像", IMAGE), ("运控", CONTROL)):
        if any(re.fullmatch(rule, path) for rule in allow.get(batch, ())):
            return kind
    return None


def fingerprint(path: Path) -> bytes:
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or path.resolve() != path:
        raise ValueError(f"文件路径异常 {path}")
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.digest()


def _batch(batch: str):
    root = ROOT / batch
    if not root.is_dir() or root.resolve() != root:
        raise ValueError(f"实录目录缺失或为链接 {root}")
    files = []
    for folder, subdirs, names in os.walk(root, followlinks=False):
        subdirs[:] = [n for n in subdirs if n not in {"主板文件", "长时工具", "unit_tests", "复核工具"}]
        for name in names:
            source = Path(folder) / name
            relative = source.relative_to(root).as_posix()
            kind = classify(batch, relative)
            if not kind:
                continue
            if relative in ("历史记录/p.tar.zst", "历史记录/p.files", "历史记录/lists/p"):
                day = local_day(PMU_FIRST)
            elif batch in CAMERAS:
                day = datetime.strptime(batch.split("_")[-2], "%Y%m%d").date().isoformat()
            else:
                day = local_day(START[batch])
            files.append((source, f"{day}/{kind}/{batch}/{relative}"))
    h = hashlib.sha256()
    for path, dest in sorted(files):
        h.update(dest.encode() + b"\0" + fingerprint(path))
    return files, h.hexdigest()


# Aggregate over sorted relative destinations and their individual SHA-256 digests.
# Adding a file or changing an approved name's contents requires a fresh local review.
REVIEWED = {
    BOARD: "3dac3bbb4ac2827a4095f40fdaee0cc463e7c1c384456f57a1abefd38b8cc35a",
    RETEST: "bc2009ba4e3ea2513f19943ce4ea34aebde23531a7ceef2b934fb1937c54d9dd",
    AUTO: "c659291af5d746b7ffb82543c0f172c172c51edff5c1a2a752599d771a820c48",
    EARLY: "9ac7f7d4661855932ef647ad7f2ad7a18b4fb0b1648f8588922131ce3f9b46d8",
    CAMERAS[0]: "2384f35afe58903d77b3b294db1698023fba846bf9d2acc3cf24032646571e83",
    CAMERAS[1]: "5e02247392f043552018e604cad480b744dc3a17f5892e6fa03784956b9e7c79",
}


def collect() -> list[tuple[Path, str]]:
    result = []
    for batch in (*START, *CAMERAS):
        files, digest = _batch(batch)
        if digest != REVIEWED.get(batch):
            raise ValueError(f"实录清单或内容与核验版本不符 {ROOT/batch}")
        result.extend(files)
    return sorted(result, key=lambda item: item[1])


PACKAGE_INDEX_SHA256 = "50e4730c7ec3b2080530c74c38aa2471b2adcc1be1e10aa16e6f362944cd2476"


def trusted_package(path: Path, sha256: str) -> bool:
    """Check a caller's fresh file digest against the reviewed, immutable index."""
    base = ROOT / BOARD
    if (path.parent != base / "历史记录" or path.resolve() != path or not path.is_file()
            or not re.fullmatch(rf"{ARCHIVE}\.tar\.zst", path.name)):
        return False
    manifest = base / "SHA256SUMS"
    if manifest.resolve() != manifest or not manifest.is_file():
        return False
    data = manifest.read_bytes()
    if hashlib.sha256(data).hexdigest() != PACKAGE_INDEX_SHA256:
        return False
    return f"{sha256}  历史记录/{path.name}".encode() in data.splitlines()
