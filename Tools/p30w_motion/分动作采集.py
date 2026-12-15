#!/usr/bin/python3
"""P30W 单人分动作只读采集。在持续采集的场次内标记手动动作，并按动作导出。"""
import argparse
import fcntl
import json
from pathlib import Path
import runpy
import sys
import subprocess
import time

ROOT = Path.home() / "Workspace/RoboDog/实验/P30W_运动采集"
MOTION = Path(__file__).resolve().with_name("motion")
if not MOTION.is_file():
    MOTION = Path.home() / "Workspace/RoboDog/Tools/p30w_motion/motion"
TOOLS = runpy.run_path(str(MOTION))
ACTIONS = ("左横移", "右横移", "前进", "后退", "原地左旋", "原地右旋", "行进左转", "行进右转")
TOPICS = ("latentos/imu", "latentos/joint_state", "latentos/joint_command_mit")
NS = 1_000_000_000


def read_json(path):
    return json.loads(path.read_text())


def online(session):
    try:
        status = read_json(session / "capture.json")
        meta = read_json(session / "session.json")
        now = time.monotonic_ns()
        return (meta["source_kind"] == "real" and str(meta["device"]).startswith("P30W")
                and meta["boot_id"] == TOOLS["BOOT"].read_text().strip()
                and status["state"] == "recording" and status["ready"] and status["transport_up"]
                and all(0 <= now - t < 2 * NS for t in [status["updated_mono_ns"],
                        *(status["last_seen_mono_ns"].get(k, 0) for k in TOPICS)]))
    except (KeyError, OSError, ValueError):
        return False


def active_session(given):
    if given:
        return given.expanduser().resolve(strict=True)
    active = [p for p in ROOT.glob("步控_*") if online(p)]
    if len(active) != 1:
        raise ValueError(f"检测到 {len(active)} 个在线 P30W 场次，请用 --session 指定目录。")
    return active[0]


def recent_camera(session, camera, max_age_s=2):
    indexes = sorted((session / "同步影像" / camera).glob("[0-9]*.jsonl"))
    for path in indexes[-2:][::-1]:
        with path.open("rb") as file:
            file.seek(max(0, path.stat().st_size - 12000))
            for row in reversed(file.readlines()):
                if not row.endswith(b"\n"):
                    continue
                try:
                    frame = json.loads(row)
                except ValueError:
                    continue
                if frame.get("jpeg_markers") and frame.get("board_unix_ns"):
                    return 0 <= time.monotonic_ns() - frame["host_rx_mono_ns"] < max_age_s * NS
    return False


class WaitingForWindow(ValueError):
    pass


def qualified_source(session, opening=False):
    if not all(recent_camera(session, name) for name in ("video0", "video2")):
        raise ValueError("正在等待两路相机的最新有效帧。")
    for source in (session / "定向遥测实录", session):
        if not online(source):
            continue
        meta = read_json(source / "session.json")
        if source != session and meta.get("parent_capture_id") != read_json(session/"session.json")["capture_id"]:
            continue
        gate = source / "三路严格稳定监测"
        for cert in sorted(gate.glob("通过_*.json"), reverse=True):
            result = read_json(cert)
            if not (result.get("ok") and result["window_s"] >= 60 and result["session_id"] == meta["capture_id"]
                    and result["host_boot_id"] == meta["boot_id"]):
                continue
            end = min(result["stats"][k]["last_host_ns"] for k in ("imu","state","target"))
            journals = [source/"events.jsonl", source/"tunnel.jsonl",session/"tunnel.jsonl"]
            interrupted = any(
                e.get("host_mono_ns", 0) > end and (e.get("event") in
                ("ssh_down","transport_down","udp_sequence_discontinuity","queue_loss") or
                (e.get("event") == "topic_silent" and e.get("topic") in TOPICS))
                for j in set(journals) if j.is_file() for row in j.read_text().splitlines()
                if row.strip() for e in [json.loads(row)])
            status_file = gate / "当前状态.json"
            live = read_json(status_file) if status_file.exists() else {}
            fresh = (live.get("session_id") == meta["capture_id"] and
                     0 <= time.time_ns() - live.get("checked_unix_ns",0) < 2*NS and
                     live.get("telemetry_fresh") and live.get("ready_60s") and live.get("window_s",0) >= 60)
            established = any(r.get("collector") == "p30w_action_clips" and
                              r.get("certification") == str(cert.relative_to(session))
                              for r in own_rows(session))
            if (interrupted or (opening and not established)) and not fresh:
                continue
            return source, cert
    raise WaitingForWindow("请等候本场 IMU、16 轴反馈、MIT 指令连续 60 秒的正式核验。")


def own_rows(session):
    log = session/"markers.jsonl"
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines() if line.strip()]


def start_action(session, action):
    # The original recorder uses the same lock and journal for URDF replay boundaries.
    with TOOLS["marker_lock"](session):
        pairs = TOOLS["action_pairs"](session)
        if any(end is None for _,end in pairs.values()):
            raise ValueError("已有打开的动作，先按回车或用 --end 记录结束。")
        with (session/"record.lock").open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                pass
            else:
                raise ValueError("原始遥测采集进程已退出。")
        source, cert = qualified_source(session, opening=True)
        number = 1
        while f"{action}_{number:03d}" in pairs:
            number += 1
        name = f"{action}_{number:03d}"
        row = TOOLS["timestamp"]("start")
        row.update(name=name, action=action, collector="p30w_action_clips",
                   capture_id=read_json(session/"session.json")["capture_id"],
                   telemetry_source=str(source.relative_to(session)),
                   certification=str(cert.relative_to(session)))
        TOOLS["append"](session/"markers.jsonl", row)
    print(f"已开始记录 {name}。请用遥控器操作，停稳后记录结束。",flush=True)
    return name


def end_action(session):
    if read_json(session/"session.json")["boot_id"] != TOOLS["BOOT"].read_text().strip():
        raise ValueError("工作站已重启，本场无法补写准确的动作结束时刻。")
    with TOOLS["marker_lock"](session):
        rows = own_rows(session)
        pairs = TOOLS["action_pairs"](session)
        opens = [r for r in rows if r.get("collector") == "p30w_action_clips"
                 and r["event"] == "start" and pairs[r["name"]][1] is None]
        if len(opens) != 1:
            raise ValueError("没有由本程序开始、等待结束的动作。")
        name = opens[0]["name"]
        row = TOOLS["timestamp"]("end")
        row.update(name=name, collector="p30w_action_clips")
        TOOLS["append"](session/"markers.jsonl",row)
    print(f"已保存 {name} 的结束时刻。",flush=True)
    return name


def export_marked(session, selected=None):
    pending = False
    with TOOLS["marker_lock"](session):
        rows = own_rows(session)
        pairs = TOOLS["action_pairs"](session)
    for row in rows:
        if row.get("collector") != "p30w_action_clips" or row["event"] != "start":
            continue
        name = row["name"]
        if selected and name != selected:
            continue
        begin,end = pairs[name]
        if end is None:
            print(name,"等待结束标记");continue
        source = session/row["telemetry_source"]
        output = session/"分动作数据"/name
        result = export_action(session,name,begin,end,source,output)
        pending |= result["status"] == "pending"
        print(name, {"exported":"已导出","incomplete":"已导出并标注缺项","pending":"等待分片或逐帧索引封口，可重试导出"}.get(result["status"],result["status"]),output,flush=True)
    return pending


def finish_export(session, name):
    if not export_marked(session, name):
        return
    journal = session / "分动作数据" / f"{name}.导出日志"
    with journal.open("ab") as stream:
        subprocess.Popen([sys.executable,"-u",str(Path(__file__).resolve()),"--session",str(session),"--wait-export",name],
                         stdin=subprocess.DEVNULL,stdout=stream,stderr=stream,start_new_session=True)


def menu():
    return "  ".join(f"{i} {name}" for i,name in enumerate(ACTIONS,1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--session", type=Path, help="省略时自动识别本机正在录制的 P30W 场次")
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--list", action="store_true", help="列出动作和方向")
    group.add_argument("--status", action="store_true", help="查看正式开场核验和分段状态")
    group.add_argument("--start", choices=ACTIONS, help="开始一次手动动作")
    group.add_argument("--end", action="store_true", help="结束打开的动作")
    group.add_argument("--export", action="store_true", help="按已结束的动作导出，支持重试")
    group.add_argument("--wait-export", metavar="已结束动作名", help=argparse.SUPPRESS)
    opt=parser.parse_args()
    if opt.list:
        print(menu());return
    session=active_session(opt.session)
    print("场次",session,flush=True)
    if opt.status:
        src,cert=qualified_source(session)
        print("本场已通过连续 60 秒核验",cert,"遥测源",src)
        statefile=src/"三路严格稳定监测/当前状态.json"
        if statefile.exists():
            health=read_json(statefile)
            print(f"本次检查记录的当前连续时长 {health.get('window_s',0):.3f} 秒，核验时间戳 {health.get('checked_unix_ns')}。")
        for name,(a,b) in TOOLS["action_pairs"](session).items():
            print(name,"进行中" if b is None else f"{(b-a)/NS:.3f} 秒")
        return
    if opt.start:
        start_action(session,opt.start);return
    if opt.end:
        finish_export(session,end_action(session));return
    if opt.wait_export:
        expires=time.monotonic()+180
        while export_marked(session,opt.wait_export) and time.monotonic()<expires:
            time.sleep(4)
        return
    if opt.export:
        export_marked(session);return
    print("按机身方向选动作。输入编号并回车后开始标记，停稳后再按回车结束。")
    print("e 导出已完成的动作，r 结束尚未关闭的动作，q 退出。原始录像和遥测持续采集。")
    while True:
        choice=input(menu()+"\n选择 > ").strip().lower()
        try:
            if choice=="q":return
            if choice=="e":export_marked(session);continue
            if choice=="r":name=end_action(session)
            elif choice in map(str,range(1,len(ACTIONS)+1)):
                while True:
                    try:
                        name=start_action(session,ACTIONS[int(choice)-1])
                        break
                    except WaitingForWindow:
                        print("等待开场连续 60 秒。请保持静止，看到“已开始记录”再做动作。",flush=True)
                        time.sleep(5)
                input("动作完成并停稳后按回车 > ")
                end_action(session)
            else:
                print("请输入菜单中的编号或字母。");continue
            finish_export(session,name)
        except (OSError,ValueError) as exc:
            print(str(exc),file=sys.stderr,flush=True)



def export_action(session: Path, name: str, start_ns: int, end_ns: int, source: Path, out: Path):
    """导出主机单调时钟 [start_ns, end_ns) 的原件和索引，允许原路径重试。"""
    from contextlib import ExitStack, closing
    import bisect
    import collections
    import gzip
    import json
    import sqlite3
    import tempfile

    session, source, out = map(lambda p: Path(p).resolve(), (session, source, out))
    if not 0 <= start_ns < end_ns:
        raise ValueError("动作的结束时刻必须晚于开始时刻")
    identity = dict(name=name, session=str(session), telemetry_source=str(source),
                    start_ns=start_ns, end_ns=end_ns, time_basis="host_monotonic_ns_[start,end)")
    if out.exists():
        saved = json.loads((out / "manifest.json").read_text())
        if not all(saved.get(k) == v for k, v in identity.items()):
            raise FileExistsError(f"目标目录已用于其他动作或数据来源：{out}")
        return saved
    topics = ("latentos/imu", "latentos/joint_state", "latentos/joint_command_mit")
    wire_lengths = dict(zip(topics, (132,842,1098)))
    limits = dict(zip(topics, (10_000_000, 4_000_000, 4_000_000)))
    cameras = ("video0", "video2")
    images = session / "同步影像"
    db = images / "时间对齐" / "逐帧IMU.sqlite3"
    state = json.loads((source / "capture.json").read_text())
    live = state.get("state") == "recording"
    parent_state = json.loads((session / "capture.json").read_text())
    parent_live = parent_state.get("state") == "recording"

    def pending(reason):
        return dict(identity, status="pending", reason=reason)

    def emit(f, row):
        f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"))+"\n")

    shards = sorted((source / "raw").glob("*.jsonl.gz"))
    # 每个已封口分段只取首行，二分定位动作开始所在分段。
    def first_time(p):
        with gzip.open(p, "rb") as f:
            return int(json.loads(f.readline())[1])

    class ShardStarts:
        def __len__(self):
            return len(shards)
        def __getitem__(self, i):
            return first_time(shards[i])

    left = max(0, bisect.bisect_right(ShardStarts(), start_ns)-1)
    counts, first, last = collections.Counter(), {}, {}
    frame_counts, frame_last = collections.Counter(), {}
    problems, paired = collections.Counter(), collections.Counter()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".动作导出-") as temp:
        stage = Path(temp) / "result"
        stage.mkdir(mode=0o700)
        with (stage / "缺口.jsonl").open("x", encoding="utf-8") as log:
            def problem(kind, **detail):
                problems[kind] += 1
                emit(log, dict(kind=kind, **detail))

            max_closed = None
            with gzip.open(stage / "raw.jsonl.gz", "wb", compresslevel=1) as dst:
                for shard in shards[left:]:
                    if first_time(shard) >= end_ns:
                        max_closed = end_ns
                        break
                    with gzip.open(shard, "rb") as f:
                        for line in f:
                            _, t, topic, wire = json.loads(line)
                            max_closed = t
                            if t >= end_ns:
                                break
                            if t < start_ns or topic not in limits:
                                continue
                            dst.write(line)
                            counts[topic] += 1
                            first.setdefault(topic, t)
                            payload = bytes.fromhex(wire)
                            board = int.from_bytes(payload[17:25], "little", signed=True)
                            if (len(payload) != wire_lengths[topic] or payload[:4] != b"LOCD" or
                                payload[16] != 1 or board <= 0 or (topic != topics[0] and payload[25] != 16)):
                                problem("invalid_payload", topic=topic, host_ns=t)
                            if topic in last:
                                prev, prev_board = last[topic]
                                hd, bd = t-prev, board-prev_board
                                if hd < 0 or hd > 20_000_000 or not 0 < bd <= limits[topic]:
                                    problem("telemetry_interval", topic=topic, host_ns=t, host_dt_ns=hd,
                                            board_dt_ns=bd, previous_host_ns=prev)
                            last[topic] = (t, board)
                    if max_closed is not None and max_closed >= end_ns:
                        break
            if live and (max_closed is None or max_closed < end_ns):
                return pending("等待遥测原始分段封口")
            for topic in topics:
                if not counts[topic]:
                    problem("empty_topic", topic=topic)
                elif first[topic]-start_ns > 20_000_000 or end_ns-last[topic][0] > 20_000_000:
                    problem("telemetry_boundary", topic=topic, first_host_ns=first[topic],
                            last_host_ns=last[topic][0])

            def source_events(path, camera=None):
                if not path.is_file():
                    problem("missing_event_log", source=str(path))
                    return
                with path.open() as f:
                    for line in f:
                        if not line.endswith("\n"):
                            break
                        item = json.loads(line)
                        t = item.get("host_mono_ns")
                        if t is None:
                            continue
                        first_t = item.get("gap_start_mono_ns", t)
                        last_t = item.get("gap_end_mono_ns", t)
                        if first_t >= end_ns or last_t < start_ns:
                            continue
                        if item.get("topic") not in (*topics, None):
                            continue
                        if item["event"] in {"queue_loss","transport_down","topic_silent","topic_resumed",
                                             "udp_sequence_discontinuity","sequence_gap","frame_flagged","stream_end"}:
                            problem("source_event", source=str(path), camera=camera, event=item)
            source_events(source / "events.jsonl")
            for camera in cameras:
                source_events(images / camera / "events.jsonl", camera)

            waiting = False
            with gzip.open(stage / "逐帧IMU.jsonl.gz", "wt", encoding="utf-8", compresslevel=1) as idx:
                if not db.is_file():
                    if parent_live:
                        return pending("等待双路逐帧IMU索引")
                    problem("missing_frame_database", source=str(db))
                else:
                    with closing(sqlite3.connect(db.as_uri()+"?mode=ro", uri=True)) as conn:
                        conn.row_factory = sqlite3.Row
                        conn.execute("BEGIN")
                        # 相机指针永远指向父场原件，包括选择定向 UDP 数采的动作。
                        for camera in cameras:
                            latest = conn.execute("SELECT max(host_rx_mono_ns) FROM frame_imu_board WHERE camera=?",
                                                  (camera,)).fetchone()[0]
                            if latest is None or latest < end_ns:
                                if parent_live and parent_state.get("updated_mono_ns",0) < end_ns+30_000_000_000:
                                    waiting = True
                                else:
                                    problem("camera_coverage", camera=camera, last_indexed_ns=latest)
                            rows = conn.execute("SELECT * FROM frame_imu_board WHERE camera=? AND "
                                                "host_rx_mono_ns>=? AND host_rx_mono_ns<? ORDER BY host_rx_mono_ns",
                                                (camera,start_ns,end_ns))
                            sizes = {}
                            for row in rows:
                                item = dict(row)
                                t, seq, epoch = (item[k] for k in ("host_rx_mono_ns","sequence","camera_epoch"))
                                status = item["board_match_status"]
                                frame_counts[camera] += 1
                                paired[(camera, status)] += 1
                                previous = frame_last.get(camera)
                                if previous:
                                    pt, ps, pe = previous
                                    if seq != ((ps+1) & 0xffffffff) or pe != epoch or t-pt > 200_000_000:
                                        problem("frame_interval", camera=camera, host_ns=t, previous_seq=ps,
                                                seq=seq, previous_epoch=pe, epoch=epoch, host_dt_ns=t-pt)
                                elif t-start_ns > 200_000_000:
                                    problem("camera_start_boundary", camera=camera, first_host_ns=t)
                                frame_last[camera] = (t,seq,epoch)
                                ref = (images / item["mjpg_file"]).resolve()
                                if ref.parent != (images / camera).resolve():
                                    raise ValueError("图像索引中的来源目录与相机不符")
                                if ref not in sizes:
                                    sizes[ref] = ref.stat().st_size if ref.is_file() else 0
                                off, size = item["offset_bytes"], item["length_bytes"]
                                valid = off >= 0 and size > 0 and off+size <= sizes[ref]
                                meta = json.loads(item.get("metadata_json") or "{}")
                                if not valid or item.get("v4l2_flags",0)&0x40 or meta.get("jpeg_markers") is False:
                                    problem("invalid_jpeg_reference", camera=camera, sequence=seq, host_ns=t)
                                if status == "pending" and parent_live:
                                    waiting = True
                                elif status not in ("matched","matched_host_jitter"):
                                    problem("unpaired_frame", camera=camera, sequence=seq, host_ns=t, status=status)
                                emit(idx,item)
                            if not frame_counts[camera]:
                                problem("empty_camera", camera=camera)
                            elif end_ns-frame_last[camera][0] > 200_000_000:
                                problem("camera_end_boundary", camera=camera,last_host_ns=frame_last[camera][0])
            if waiting:
                return pending("等待两路图像建立索引并完成IMU配对")
            # 已封口才复制 JPEG。每次读取一帧，保留原始压缩字节及驱动时间。
            with ExitStack() as video_files:
                clips = {c:video_files.enter_context((stage/f"{c}.mjpg").open("xb")) for c in cameras}
                offsets = video_files.enter_context(gzip.open(stage/"录像帧位置.jsonl.gz","wt",encoding="utf-8"))
                indexes = video_files.enter_context(gzip.open(stage/"逐帧IMU.jsonl.gz","rt",encoding="utf-8"))
                for row in indexes:
                    frame = json.loads(row)
                    camera = frame["camera"]
                    size = frame["length_bytes"]
                    ptr = frame["offset_bytes"]
                    source_file = images/frame["mjpg_file"]
                    if ptr < 0 or size <= 0 or not source_file.is_file():
                        continue
                    with source_file.open("rb") as original:
                        original.seek(ptr)
                        data = original.read(size)
                    if len(data) != size:
                        problem("short_jpeg",camera=camera, sequence=frame["sequence"])
                        continue
                    clip = clips[camera]
                    pos = clip.tell()
                    clip.write(data)
                    emit(offsets,dict(camera=camera,sequence=frame["sequence"],camera_epoch=frame["camera_epoch"],
                                      board_unix_ns=frame.get("board_unix_ns"),host_rx_mono_ns=frame["host_rx_mono_ns"],
                                      file=f"{camera}.mjpg",offset_bytes=pos,length_bytes=size))
        manifest = dict(identity,status="incomplete" if problems else "exported",
                        telemetry_counts={t:counts[t] for t in topics},
                        frame_counts={c:frame_counts[c] for c in cameras},
                        board_frame_status={c:{st:n for (k,st),n in paired.items() if k==c} for c in cameras},
                        issues=dict(problems), jpeg_root=str(images), frame_imu_raw_root=str(session/"raw"),
                        video_files={c:f"{c}.mjpg" for c in cameras},video_offsets="录像帧位置.jsonl.gz",
                        frame_index_file="逐帧IMU.jsonl.gz",raw_file="raw.jsonl.gz",issue_file="缺口.jsonl")
        (stage/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+"\n")
        try:
            stage.rename(out)
        except OSError:
            if not (out/"manifest.json").is_file():
                raise
            saved=json.loads((out/"manifest.json").read_text())
            if not all(saved.get(k) == v for k,v in identity.items()):
                raise
            return saved
    return manifest

if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        print("\n已关闭标记窗口。若已有打开的动作，请在实际停稳时使用 --end。", file=sys.stderr)
    except (OSError, ValueError, KeyError, json.JSONDecodeError) as error:
        print(str(error), file=sys.stderr)
        sys.exit(2)
