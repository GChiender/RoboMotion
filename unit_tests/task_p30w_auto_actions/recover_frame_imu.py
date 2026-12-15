"""Recover a sealed trial's camera–IMU pairings from the parallel native recorder, offline."""
import argparse
import bisect
from collections import Counter
from contextlib import ExitStack
import gzip
import hashlib
import json
from pathlib import Path
import statistics
import struct
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools/p30w_motion"))
from auto_action_data import _first_host
from auto_action_sdk import decode_imu_heading, load_vendor
from auto_turn_tail import _check_capture_events

MS = 1_000_000
IMU = "latentos/imu"
EDGE = struct.Struct("<BQQQQQQ")


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def rows(path):
    with (gzip.open(path, "rt") if path.suffix == ".gz" else path.open()) as stream:
        return list(map(json.loads, stream))


def file_sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024*1024), b""):
            digest.update(block)
    return digest.hexdigest()


def recover(trial):
    from latentos.codec import ImuData
    session = trial.parents[1]
    data = trial / "data"
    meta = json.loads((trial / "trial.json").read_text())
    manifest = json.loads((data / "manifest.json").read_text())
    source = (session / meta["source"]).resolve()
    require(source.is_relative_to(session) and source != session and Path(manifest["telemetry_source"]) == source,
            "directed source identity")
    parent, directed = [json.loads((p/"session.json").read_text()) for p in (session,source)]
    require(parent["capture_id"] == meta["capture_id"] == directed["parent_capture_id"]
            and directed["capture_id"] == meta["source_capture_id"]
            and parent["device"] == directed["device"] == meta["device"]
            and parent["boot_id"] == directed["boot_id"] == meta["boot_id"]
            and parent["source_kind"] == directed["source_kind"] == "real", "capture identity")
    require(directed["edge_struct"] == EDGE.format and directed["topic_order"][0] == IMU, "edge schema")
    files = {trial/"trial.json", session/"session.json", source/"session.json", session/"tunnel.jsonl",
             source/"events.jsonl", session/"events.jsonl", data/"manifest.json", data/"export.json",
             data/"逐帧IMU.jsonl.gz", data/"录像帧位置.jsonl.gz"}
    originals = rows(data/"逐帧IMU.jsonl.gz")
    locators = rows(data/"录像帧位置.jsonl.gz")
    key = lambda r:(r["camera"],r["camera_epoch"],r["sequence"])
    loc = {key(r):r for r in locators}
    require(len(locators) == len(originals) == len(loc) == len(set(map(key,originals))), "duplicate/missing frames")
    require(dict(Counter(r["camera"] for r in originals)) == manifest["frame_counts"], "wrong totals")
    first = min(r["host_rx_mono_ns"] for r in originals) - 2_000*MS
    last = max(r["host_rx_mono_ns"] for r in originals) + 250*MS
    _check_capture_events(source, {IMU}, first, last)
    _check_capture_events(session, set(), first, last)
    transport = rows(session/"tunnel.jsonl")
    epoch = {(r["transport"],r["boot_id"]) for r in originals}
    require(len(epoch)==1 and next(iter(epoch))[1], "ambiguous camera boot/transport")
    transport_id, camera_boot = next(iter(epoch))
    require([e for e in transport if e["host_mono_ns"]==transport_id and e["event"]=="ssh_up"] and
            all(e["event"]=="ssh_up" and e["host_mono_ns"]==transport_id
                for e in transport if transport_id <= e["host_mono_ns"] <= last), "interrupted captured SSH epoch")
    shards = sorted((source/"raw").glob("*.jsonl.gz"))
    window = shards[max(0,bisect.bisect_right(shards,first,key=_first_host)-1):bisect.bisect_right(shards,last,key=_first_host)]
    packets, stamps = [], []
    unchanged = 0
    last_inertial = None
    for raw in window:
        files.add(raw)
        with gzip.open(raw, "rt") as stream:
            for lineno,line in enumerate(stream,1):
                wall,host,topic,wire = json.loads(line)
                if topic != IMU or not first <= host <= last:
                    continue
                payload = bytes.fromhex(wire)
                board,_,_ = decode_imu_heading(payload)
                msg = ImuData.decode(payload)
                inertial = tuple(getattr(v,axis) for v in (msg.acceleration,msg.angular_velocity) for axis in "xyz")
                if inertial != last_inertial:
                    unchanged = board
                    last_inertial = inertial
                require(board-unchanged < 100*MS and (not stamps or board>stamps[-1]), "frozen/reordered native IMU")
                stamps.append(board)
                packets.append(dict(board_ns=board, host_mono_ns=host, host_unix_ns=wall, wire_hex=wire,
                                    shard=str(raw.relative_to(session)), line_1based=lineno))

    required = {}
    for f in originals:
        for prefix in ("previous","next"):
            path = session/"raw"/f[prefix+"_imu_shard"]
            require(path.resolve().parent == (session/"raw").resolve(), "invalid primary shard")
            required.setdefault(path,set()).add(f[prefix+"_imu_line"])
    primary = {}
    for path,lines in required.items():
        files.add(path)
        with gzip.open(path, "rt") as stream:
            for idx,line in enumerate(stream,1):
                if idx in lines:
                    _,host,topic,wire=json.loads(line)
                    require(topic==IMU,"primary reference is a different topic")
                    primary[(path.name,idx)] = (host,wire)
    edgefile = source / "接收边沿.bin"
    edge_hits = {}
    with edgefile.open("rb") as edge:
        edge.seek(0,2)
        count = edge.tell() // EDGE.size
        def edge_host(i):
            edge.seek(i*EDGE.size)
            return EDGE.unpack(edge.read(EDGE.size))[-1]
        start = bisect.bisect_left(range(count),first,key=edge_host)
        edge.seek(start*EDGE.size)
        for n in range(start,count):
            blob = edge.read(EDGE.size)
            k,seq,board,callback,kernel,wall,host = EDGE.unpack(blob)
            if host > last: break
            if k or host < first: continue
            require(board not in edge_hits, "duplicate directed inertial edge")
            edge_hits[board] = (seq,callback,wall,host,n*EDGE.size,hashlib.sha256(blob).hexdigest())
    for p in packets:
        seq,callback,wall,host,offset,digest = edge_hits[p["board_ns"]]
        require((wall,host)==(p["host_unix_ns"],p["host_mono_ns"]), "edge and native shard differ")
        p.update(sequence=seq, board_callback_mono_ns=callback, edge_offset_bytes=offset, edge_sha256=digest)
    result = []
    images = Path(manifest["jpeg_root"]).resolve()
    require(images == (session/"同步影像").resolve(), "camera root identity")
    with ExitStack() as stack:
        handles = {}
        def read_frame(path,at,size):
            if path not in handles:handles[path] = stack.enter_context(path.open("rb"))
            stream=handles[path]; stream.seek(at); return stream.read(size)
        for f in originals:
            ident = key(f)
            camera, _, _ = ident
            require(camera in ("video0","video2"), "unexpected camera")
            pos = loc[ident]
            t = f["board_unix_ns"]
            m = json.loads(f["metadata_json"])
            require(pos["board_unix_ns"] == t == m["v4l2_mono_ns"]+m["clock_offset_ns"]
                    and pos["host_rx_mono_ns"] == f["host_rx_mono_ns"] == m["host_rx_mono_ns"]
                    and m["v4l2_mono_ns"] == f["v4l2_mono_ns"] and m["boot_id"]==f["boot_id"]
                    and m["clock_uncertainty_ns"] == f["clock_uncertainty_ns"]
                    and 0 <= m["clock_uncertainty_ns"] <= MS
                    and m["jpeg_markers"] and m["v4l2_flags"] == f["v4l2_flags"]
                    and m["v4l2_flags"] & 0xe000 == 0x2000 and not m["v4l2_flags"] & 0x40, "invalid camera timestamp")
            clip=data/pos["file"]; src=(images/f["mjpg_file"]).resolve()
            require(clip == data/(camera+".mjpg") and src.parent == images/camera and pos["offset_bytes"]>=0 and
                    f["offset_bytes"]>=0 and pos["length_bytes"]==f["length_bytes"]>0,"invalid JPEG reference")
            files.add(clip)
            jpeg=read_frame(clip,pos["offset_bytes"],pos["length_bytes"])
            require(jpeg[:2]==b"\xff\xd8" and jpeg[-2:]==b"\xff\xd9"
                    and len(jpeg)==pos["length_bytes"] and jpeg==read_frame(src,f["offset_bytes"],len(jpeg)), "JPEG mismatch")
            j=bisect.bisect_left(stamps,t)
            require(0<j<len(stamps),"outside native IMU")
            l,r=packets[j-1],packets[j]
            dt = r["board_ns"]-l["board_ns"]; dh=r["host_mono_ns"]-l["host_mono_ns"]
            require(0<dt<=10*MS and 0<=dh<=20*MS and r["sequence"]==l["sequence"]+1
                    and 0 < r["board_callback_mono_ns"]-l["board_callback_mono_ns"] <= 20*MS and
                    max(abs(p["host_mono_ns"]-f["host_rx_mono_ns"]) for p in (l,r)) <= 2_000*MS, "directed bracket discontinuity")
            for side,packet in (("previous",l),("next",r)):
                src_key=(f[side+"_imu_shard"],f[side+"_imu_line"])
                require(packet["board_ns"]==f[side+"_imu_ns"] and packet["wire_hex"]==primary[src_key][1],
                        "primary and directed native IMU bytes differ")
            nearest = min((l,r), key=lambda p:abs(p["board_ns"]-t))
            result.append(dict(camera=camera, sequence=f["sequence"], camera_epoch=f["camera_epoch"],board_unix_ns=t,
                               camera_boot_id=camera_boot, camera_clock_uncertainty_ns=m["clock_uncertainty_ns"],
                               original_status=f["board_match_status"], original_row_id=f["id"],
                               original_imu_host_interval_ns=f["imu_host_interval_ns"],
                               sealed_video=pos, frame_sha256=hashlib.sha256(jpeg).hexdigest(), directed_status="matched",
                               left=l,right=r,frame_minus_left_ns=t-l["board_ns"],right_minus_frame_ns=r["board_ns"]-t,
                               native_host_interval_ns=dh,nearest_minus_frame_ns=nearest["board_ns"]-t))
    return result,dict(run_uuid=meta["run_uuid"],trial=trial.name, capture_id=meta["capture_id"],
                       source_capture_id=meta["source_capture_id"],camera_boot_id=camera_boot,transport_epoch=transport_id,
                       edge_file=str(edgefile.relative_to(session)),edge_reference="49-byte record; byte offset and SHA-256 provided in each native reference",
                       scope="Companion to the unchanged sealed export. Same-board frame timestamp pairing; camera exposure-to-IMU physical delay is unmeasured.",
                       criteria="Native board interval <=10ms, native receive interval <=20ms, consecutive directed sequence, unfrozen IMU, valid monotonic V4L2 timestamp with uncertainty <=1ms and same captured transport/boot. Nearest packet within bracketing native IMUs. Both primary reference payloads and both directed payloads matched byte-for-byte for every frame. Original JPEG compared against sealed video bytes.",
                       files_sha256={str(p.relative_to(session)):file_sha(p) for p in sorted(files)})


def summarize(records):
    table = {}
    for camera in sorted(set(r["camera"] for r in records)):
        a = [r for r in records if r["camera"]==camera]
        delta = sorted(abs(r["nearest_minus_frame_ns"])/MS for r in a)
        table[camera]=dict(frames=len(a),original_status=dict(Counter(r["original_status"] for r in a)),
                           supplemental_matched=len(a),median_abs_delta_ms=statistics.median(delta),max_abs_delta_ms=max(delta),
                           max_board_interval_ms=max((r["right"]["board_ns"]-r["left"]["board_ns"])/MS for r in a),
                           max_directed_host_interval_ms=max(r["native_host_interval_ns"]/MS for r in a))
    return table


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trial",type=Path)
    args=parser.parse_args()
    trial=args.trial.resolve(strict=True)
    load_vendor()
    records,report=recover(trial)
    report.update(cameras=summarize(records), total=len(records),
                  recovered=sum(r["original_status"]=="imu_gap" for r in records))
    output=trial/"补充配对_定向IMU"
    if output.exists():
        existing=json.loads((output/"report.json").read_text())
        table=output/"frame_imu.jsonl.gz"
        require(rows(table)==records and {**report,"table_sha256":file_sha(table)}==existing,"existing supplement differs")
    else:
        with tempfile.TemporaryDirectory(dir=trial) as temporary:
            stage=Path(temporary)/"stage";stage.mkdir()
            table=stage/"frame_imu.jsonl.gz"
            with gzip.open(table,"wt",encoding="utf-8") as dst:
                for row in records:dst.write(json.dumps(row,ensure_ascii=False,separators=(",",":"))+"\n")
            report["table_sha256"]=file_sha(table)
            (stage/"report.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
            require(rows(table)==records,"failed output readback")
            stage.rename(output)
    print(json.dumps({k:report[k] for k in ("total","recovered","cameras")},ensure_ascii=False,indent=2))
