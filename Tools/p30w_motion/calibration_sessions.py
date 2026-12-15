"""Read immutable local P30W session inputs and keep entire recordings in one split."""

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import re
import zipfile
import zlib

import numpy as np


def read_json(path):
    return json.loads(path.read_text())


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as reader:
        for block in iter(lambda: reader.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def artifact_key(value):
    blob = json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(blob).hexdigest()


def read_events(path):
    with path.open() as reader:
        for line in reader:
            event = json.loads(line)
            ident = event["id"]
            if not isinstance(ident, str) or not ident.isascii() or not ident.isdecimal():
                raise ValueError(f"非法窗口编号 {ident!r}")
            if not isinstance(event.get("changes"), list):
                raise ValueError(f"窗口缺少指令变化清单 {ident}")
            yield event


@contextmanager
def read_locks(folder):
    with ExitStack() as stack:
        for name in ("record.lock", "capture-writer.lock"):
            lock = folder / name
            if lock.is_file():
                f = stack.enter_context(lock.open("rb"))
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except BlockingIOError:
                    raise ValueError(f"采集尚在进行 {folder}") from None
        yield


def raw_provenance(shards):
    """Hash decompressed bytes per shard and across all shards, including native receipt clocks."""
    full = hashlib.sha256()
    hashes = []
    low = high = None
    mono_low = mono_high = previous = None
    regressions = 0
    for path in shards:
        digest = hashlib.sha256()
        count = 0
        with gzip.open(path, "rb") as f:
            for line in f:
                digest.update(line)
                full.update(line)
                row = json.loads(line)
                if not isinstance(row, list) or len(row) != 4:
                    raise ValueError(f"原始采集行格式无效 {path}")
                wall, mono, topic, payload = row
                if (
                    type(wall) is not int
                    or type(mono) is not int
                    or not isinstance(topic, str)
                    or not isinstance(payload, str)
                    or len(payload) % 2
                ):
                    raise ValueError(f"原始采集字段无效 {path}")
                low, high = (
                    min(low, wall) if low is not None else wall,
                    max(high, wall) if high is not None else wall,
                )
                mono_low = min(mono_low, mono) if mono_low is not None else mono
                mono_high = max(mono_high, mono) if mono_high is not None else mono
                regressions += int(previous is not None and mono < previous)
                previous = mono
                count += 1
        if not count:
            raise ValueError(f"原始分段为空 {path}")
        hashes.append(digest.hexdigest())
    if not hashes:
        raise ValueError("缺少可核验的已关闭原始分段")
    return dict(
        raw_hashes=hashes,
        raw_stream_sha256=full.hexdigest(),
        host_unix_range=[low, high],
        host_mono_range=[mono_low, mono_high],
        host_mono_regressions=regressions,
    )


def native_shards(folder, capture, summary):
    manifest = folder / "command_events/extraction.json"
    extraction = read_json(manifest) if manifest.is_file() else {}
    recovered = bool(extraction.get("unverified_tail") and summary.get("unverified_tail"))
    state = capture.get("state")
    if state not in {"completed", "incomplete", "stopped"} and not (
        recovered and state in {"recording", "failed"}
    ):
        raise ValueError(f"请先收尾或恢复录制 {folder}")
    raw = folder / "raw"
    names = sorted(p.name for p in raw.glob("*.jsonl.gz"))
    chosen = extraction.get("raw_files", names)
    if (
        not isinstance(chosen, list)
        or not chosen
        or chosen != [f"{i:06d}.jsonl.gz" for i in range(1, len(chosen) + 1)]
        or names[: len(chosen)] != chosen
    ):
        raise ValueError(f"原始分段缺失或编号不连续 {folder}")
    if not recovered and (
        names != chosen
        or list(raw.glob("*.partial*"))
        or capture.get("closed_segments", len(names)) != len(names)
    ):
        raise ValueError(f"原始分段与采集收尾记录不符 {folder}")
    return raw_provenance(raw / name for name in chosen)


@dataclass
class Source:
    root: Path
    info: dict
    files: dict
    catalog_hash: str = ""
    historical: bool = False

    def windows(self, split="holdout"):
        if self.info["analysis_status"] == "no_packets":
            events = []
        elif self.historical:
            events = [dict(id="reference", changes=[], reference_only=True)]
        else:
            catalog = self.root / "command_events/events.jsonl"
            if sha(catalog) != self.catalog_hash:
                raise ValueError(f"扫描后窗口清单发生变化 {catalog}")
            events = read_events(catalog)
        seen = False
        for e in events:
            seen = True
            key = e["id"]
            path = (
                self.root / "window.npz"
                if self.historical
                else self.root / "command_events/events" / key / "window.npz"
            )
            window = None
            reason = None
            if self.files[key] is None:
                reason = "missing_window"
            else:
                if sha(path) != self.files[key]:
                    raise ValueError(f"窗口数据指纹不一致 {path}")
                with np.load(path, allow_pickle=False) as f:
                    # Native observation arrays; omit duplicate full-state and aligned aliases.
                    keys = {
                        "t0_ns",
                        "t1_ns",
                        "send_ns",
                        "mono_ns",
                        "rx_ns",
                        "q",
                        "dq",
                        "tau",
                        "err_num",
                        "state_num",
                        "joint_names",
                        "target_fields",
                        "imu_fields",
                        "dynamics_reason",
                        "dynamics_eligible",
                        "state_epoch",
                        "state_valid",
                        "target_epoch",
                        "target_valid",
                        "imu_epoch",
                        "imu_valid",
                        "state_order",
                        "imu_order",
                        "target_order",
                        "order",
                        "joint_observation_valid",
                    }
                    keys.update(k for k in f.files if k.startswith(("raw_imu", "raw_target")))
                    window = {k: f[k] for k in keys.intersection(f.files)}
                if self.historical:
                    commands = window["raw_target"]
                    if commands.shape[0] and np.any(
                        np.abs(commands[1:, :, :6] - commands[:-1, :, :6]) > 1e-6
                    ):
                        raise ValueError("该历史片段有 MIT 变化，需由原始录制生成带事件清单的指令窗口")
                if self.historical and len(window["mono_ns"]):
                    e.update(
                        start_mono_ns=int(window["mono_ns"].min()),
                        end_mono_ns=int(window["mono_ns"].max()) + 1,
                    )
            e = dict(e, session_id=self.info["id"], window_id=key)
            yield dict(session=self.info["id"], split=split, event=e, window=window, reason=reason)
        if not seen:
            yield dict(
                session=self.info["id"],
                split=split,
                event=dict(id="no_events", session_id=self.info["id"], window_id="no_events", changes=[]),
                window=None,
                reason=self.info["analysis_status"],
            )


def archive_metadata(folder, selection, source, raw):
    # Supplementary selections share the parent comparison's verified source/database inventory.
    inventory = selection if "sessions" in selection else read_json(folder.parent / "selection.json")
    session = inventory["sessions"][str(source)]
    verification = inventory["local_store_verification"]
    rows = verification["postgres_runs"]
    candidates = []
    aligned = selection.get("aligned_npz_sha256")
    if aligned:
        candidates = [key for key, row in rows.items() if row["sha256"] == aligned]
    else:
        for key, preview in verification["preview_cache"].items():
            row = f"{key}-{raw.parent.name}"
            if Path(preview["source"]).parent == source and row in rows:
                candidates.append(row)
    if len(candidates) != 1 or not rows[candidates[0]].get("device"):
        raise ValueError(f"历史采集的设备标识无法从来源清单唯一核验 {source}")
    clocks = [session[k] for k in ("imu_first_ns", "imu_last_ns", "mit_first_ns", "mit_last_ns")]
    return rows[candidates[0]]["device"], candidates[0], [min(clocks), max(clocks)]


def archive(folder):
    s = read_json(folder / "selection.json")
    source = Path(s["source_directory"])
    rel = Path(s["raw_segment"])
    if (
        rel.is_absolute()
        or source.is_absolute()
        or ".." in rel.parts
        or ".." in source.parts
        or not source.parts
        or rel.parent.parent != source
        or rel.name != "telemetry.jsonl.gz"
    ):
        raise ValueError(f"历史原件来源路径不符 {folder}")
    raw = next((p / rel for p in folder.parents if (p / rel).is_file()), None)
    if raw is None or sha(raw) != s["raw_segment_sha256"]:
        raise ValueError(f"历史原件缺失或指纹不符 {rel}")
    whash = sha(folder / "window.npz")
    if whash != s["window_sha256"]:
        raise ValueError("历史窗口与选段指纹不符")
    m = read_json(folder / "model_checks.json")["hashes"]
    models = [v for k, v in m.items() if k.endswith(".urdf")]
    if len(models) != 1 or whash not in m.values():
        raise ValueError("历史窗口模型标识不完整")
    with np.load(folder / "window.npz", allow_pickle=False) as f:
        if (int(f["t0_ns"]), int(f["t1_ns"])) != (s["t0_ns"], s["t1_ns"]):
            raise ValueError("历史选段边界不符")
    device, device_row, full_bounds = archive_metadata(folder, s, source, raw)
    if not full_bounds[0] <= s["t0_ns"] < s["t1_ns"] <= full_bounds[1]:
        raise ValueError("历史窗口超出对应场次板端时间范围")
    segment_dirs = sorted(p for p in raw.parent.parent.iterdir() if p.is_dir() and p.name.isdecimal())
    if [p.name for p in segment_dirs] != [f"{i:06d}" for i in range(1, len(segment_dirs) + 1)]:
        raise ValueError(f"历史原始分段编号不连续 {source}")
    shards = [p / "telemetry.jsonl.gz" for p in segment_dirs]
    provenance = raw_provenance(shards)
    info = dict(
        id=str(source),
        source_kind="real",
        device=device,
        device_evidence=device_row,
        urdf_sha256=models[0],
        origin=str(source),
        start_unix_ns=provenance["host_unix_range"][0],
        analysis_status="historical_reference",
        board_range=full_bounds,
        board_range_source="source session native IMU/MIT inventory",
        window_hashes=[whash],
        selected_raw_gzip_sha256=s["raw_segment_sha256"],
        capture_path=str(folder),
        events=1,
        **provenance,
    )
    return Source(folder, info, {"reference": whash}, historical=True)


def inspect_session(path):
    folder = Path(path).expanduser().resolve()
    try:
        if (folder / "selection.json").is_file():
            return archive(folder)
        with read_locks(folder):
            return _inspect_native(folder)
    except (EOFError, gzip.BadGzipFile, zipfile.BadZipFile, zlib.error) as error:
        raise ValueError(f"采集分段或窗口损坏 {folder}: {error}") from error


def _inspect_native(folder):
    meta = read_json(folder / "session.json")
    output = folder / "command_events"
    model = meta.get("urdf_sha256")
    capture = read_json(folder / "capture.json")
    frames = capture.get("frames")
    raw = folder / "raw"
    empty = (
        capture.get("state") in {"completed", "incomplete"}
        and capture.get("closed_segments") == 0
        and isinstance(frames, dict)
        and bool(frames)
        and all(type(v) is int and v == 0 for v in frames.values())
        and not any(raw.glob("*.jsonl.gz*"))
        and not any(raw.glob("*.partial*"))
    )
    if empty and not (output / "summary.json").exists():
        summary = dict(status="no_packets", event_count=0, comparison_urdf_sha256=model)
    else:
        summary = read_json(output / "summary.json")
        if summary.get("status") not in {
            "complete",
            "no_changes",
            "no_comparable_commands",
            "partial_failure",
        }:
            raise ValueError(f"场次指令分析尚未完成 {folder}")
        if empty and summary["event_count"]:
            raise ValueError(f"零报文采集与窗口清单不符 {folder}")
        if empty:
            summary["status"] = "no_packets"
    if (
        not isinstance(model, str)
        or not re.fullmatch(r"[a-f0-9]{64}", model)
        or summary.get("comparison_urdf_sha256") != model
        or summary.get("capture_urdf_sha256", model) != model
    ):
        raise ValueError(f"采集与比较使用的 URDF 指纹不符 {folder}")
    origin = str(summary.get("session", folder))
    kind = meta.get("source_kind") or ("real" if meta.get("transport") == "pinned_ssh" else "external")
    device = meta.get("device") or "external-unverified"
    session_id = meta.get("capture_id") or meta.get("session_id")
    if not session_id:
        session_id = (
            f"{meta['boot_id']}-{meta['host_mono_ns']}"
            if meta.get("boot_id") and meta.get("host_mono_ns")
            else origin
        )
    catalog = output / "events.jsonl"
    files = {}
    first = last = None
    clock_reset = False
    for event in () if empty else read_events(catalog):
        key = event["id"]
        if key in files:
            raise ValueError("场次出现重复窗口编号")
        w = output / "events" / key / "window.npz"
        files[key] = sha(w) if w.is_file() else None
        if w.is_file():
            try:
                with np.load(w, allow_pickle=False) as f:
                    for field in ("send_ns", "raw_imu_send_ns", "raw_target_send_ns"):
                        if field not in f:
                            continue
                        t = f[field]
                        if t.ndim != 1 or t.dtype != np.int64:
                            raise ValueError(f"窗口时间字段无效 {w} {field}")
                        if t.size:
                            lo, hi = int(t.min()), int(t.max())
                            first = lo if first is None else min(first, lo)
                            last = hi if last is None else max(last, hi)
                            clock_reset |= bool(np.any(np.diff(t) <= 0))
            except zipfile.BadZipFile as exc:
                raise ValueError(f"窗口文件损坏 {w}") from exc
    if summary["event_count"] != len(files):
        raise ValueError(f"窗口数与收尾清单不符 {folder}")
    if empty:
        provenance = dict(
            raw_hashes=[],
            raw_stream_sha256=None,
            host_unix_range=None,
            host_mono_range=None,
            host_mono_regressions=0,
        )
    else:
        provenance = native_shards(folder, capture, summary)
    info = dict(
        id=str(session_id),
        origin=origin,
        source_kind=kind,
        device=device,
        urdf_sha256=model,
        board_range=None if first is None else [first, last],
        board_range_source="union of native state, MIT and IMU clocks in extracted windows",
        window_board_clock_nonincreasing=clock_reset,
        boot_id=meta.get("boot_id"),
        start_unix_ns=meta.get("host_unix_ns", (provenance["host_unix_range"] or [None])[0]),
        window_hashes=sorted(h for h in files.values() if h),
        **provenance,
        capture_path=str(folder),
        analysis_status=summary["status"],
        events=len(files),
    )
    return Source(folder, info, files, "" if empty else sha(catalog))


def check_split(train, holdout):
    all_sources = [*train, *holdout]
    if not holdout:
        raise ValueError("至少需要一个独立验证场次")
    signature = {(v["source_kind"], v["device"], v["urdf_sha256"]) for v in all_sources}
    if len(signature) != 1:
        raise ValueError("场次的数据来源类型、设备或 URDF 不一致")
    ids, origins, hashes = set(), set(), set()
    bounds = []
    prior_sources = []
    for v in all_sources:
        media = set(v["window_hashes"] + v["raw_hashes"])
        if v.get("raw_stream_sha256"):
            media.add(v["raw_stream_sha256"])
        if v["id"] in ids or v["origin"] in origins or media & hashes:
            raise ValueError(f"重复场次或数据副本，不可作为独立样本 {v['id']}")
        for prior in prior_sources:
            # Monotonic ranges are comparable only within a known host boot. Across hosts or
            # boots, a wall-clock collision conservatively leaves independence unverified.
            same_boot = v.get("boot_id") and v["boot_id"] == prior.get("boot_id")
            clock = "host_mono_range" if same_boot else "host_unix_range"
            a, b = v.get(clock), prior.get(clock)
            if a and b and max(a[0], b[0]) <= min(a[1], b[1]):
                raise ValueError(f"同设备采集主机时间重叠 {prior['id']} / {v['id']} ({clock})")
        prior_sources.append(v)
        ids.add(v["id"])
        origins.add(v["origin"])
        hashes.update(media)
        if v["board_range"] is not None:
            bounds.append((*v["board_range"], v["id"]))
    previous = None
    for lo, hi, ident in sorted(bounds):
        if previous and lo <= previous[1]:
            raise ValueError(f"同设备板端时间重叠 {previous[2]} / {ident}，请按独立场次划分")
        previous = (lo, hi, ident)
