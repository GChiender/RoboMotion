#!/usr/bin/python3
"""B 场 V4L2 帧与原始 IMU 的板端时间对齐。可重复运行或用 --follow 增量写入。"""
import argparse
import bisect
import fcntl
import gzip
import io
import json
import math
from pathlib import Path
import sqlite3
import statistics
import sys
import time

DIR = Path(__file__).resolve().parent
VIDEO = DIR.parent
SESSION = VIDEO.parent
REPO = next(p for p in SESSION.parents if (p / "Tools/p30w_motion").is_dir())
sys.path.insert(0, str(REPO / "Tools/p30w_motion"))
from prepare import TYPES, plain, values

DB = DIR / "逐帧IMU.sqlite3"
NS = 1_000_000
FIELDS = "ax ay az wx wy wz qx qy qz qw".split()
db = sqlite3.connect(DB)
db.row_factory = sqlite3.Row
db.execute("PRAGMA journal_mode=WAL")
db.execute("PRAGMA foreign_keys=ON")
db.executescript("""
CREATE TABLE IF NOT EXISTS shards(path TEXT PRIMARY KEY);
CREATE TABLE IF NOT EXISTS cursors(path TEXT PRIMARY KEY, byte_pos INTEGER);
CREATE TABLE IF NOT EXISTS imu(id INTEGER PRIMARY KEY, shard TEXT, line INTEGER,
    send_ns INTEGER, host_rx_unix_ns INTEGER, host_rx_mono_ns INTEGER, transport INTEGER,
    continuity INTEGER, frozen INTEGER, ax REAL, ay REAL, az REAL, wx REAL, wy REAL, wz REAL,
    qx REAL, qy REAL, qz REAL, qw REAL, UNIQUE(shard,line));
CREATE INDEX IF NOT EXISTS imu_time ON imu(transport,send_ns);
CREATE INDEX IF NOT EXISTS imu_epoch ON imu(continuity,send_ns);
CREATE TABLE IF NOT EXISTS empty_frame_records(
    index_file TEXT, index_byte_pos INTEGER, metadata_json TEXT, reason TEXT,
    PRIMARY KEY(index_file,index_byte_pos));
CREATE TABLE IF NOT EXISTS frames(id INTEGER PRIMARY KEY, camera TEXT, mjpg_file TEXT, offset_bytes INTEGER,
    length_bytes INTEGER, sequence INTEGER, camera_epoch INTEGER, boot_id TEXT, v4l2_flags INTEGER,
    v4l2_mono_ns INTEGER, board_unix_ns INTEGER, clock_uncertainty_ns INTEGER, host_rx_unix_ns INTEGER,
    host_rx_mono_ns INTEGER, transport INTEGER, metadata_json TEXT, status TEXT, left_id INTEGER REFERENCES imu(id),
    right_id INTEGER REFERENCES imu(id), nearest_id INTEGER REFERENCES imu(id), nearest_minus_frame_ns INTEGER,
    UNIQUE(mjpg_file,offset_bytes));
CREATE INDEX IF NOT EXISTS pending_frames ON frames(status,id);
CREATE INDEX IF NOT EXISTS frames_camera ON frames(camera,id);
CREATE VIEW IF NOT EXISTS frame_imu AS
  SELECT f.*,
  CASE WHEN f.status='matched' AND (l.frozen OR r.frozen) THEN 'imu_frozen' ELSE f.status END AS match_status,
  l.send_ns AS previous_imu_ns, r.send_ns AS next_imu_ns,
  f.board_unix_ns-l.send_ns AS frame_minus_previous_ns,
  r.send_ns-f.board_unix_ns AS next_minus_frame_ns,
  n.shard AS nearest_raw_shard, n.line AS nearest_raw_line_1based,
  n.ax, n.ay, n.az, n.wx, n.wy, n.wz, n.qx, n.qy, n.qz, n.qw
  FROM frames f LEFT JOIN imu l ON l.id=f.left_id LEFT JOIN imu r ON r.id=f.right_id
  LEFT JOIN imu n ON n.id=f.nearest_id;
""")

def journal(name):
    path = SESSION / name
    if not path.exists():
        return []
    with path.open('rb') as log:
        return [json.loads(line) for line in log if line.endswith(b'\n')]

def session_clocks():
    transport = [e for e in journal("tunnel.jsonl") if e["event"] in ("ssh_up", "ssh_down")]
    times = [e["host_mono_ns"] for e in transport]
    state = [e["host_mono_ns"] if e["event"] == "ssh_up" else -1 for e in transport]
    boundaries = sorted(e["host_mono_ns"] for e in journal("events.jsonl")
                        if e["event"] in ("transport_up","transport_down") or
                        (e.get("topic") == "latentos/imu" and e["event"] in ("topic_silent","topic_resumed","queue_loss")))
    def at(t):
        i = bisect.bisect_right(times, t)-1
        return state[i] if i>=0 else -1
    return at, boundaries

def add_imu(at, bounds):
    done = {r[0] for r in db.execute("SELECT path FROM shards")}
    pending_shards=[p for p in sorted((SESSION/"raw").glob("*.jsonl.gz")) if p.name not in done]
    if not pending_shards:return
    prev = db.execute("SELECT * FROM imu ORDER BY id DESC LIMIT 1").fetchone()
    if prev:
        epoch, ts, rx, tr = [prev[k] for k in ("continuity","send_ns","host_rx_mono_ns","transport")]
        sign = tuple(prev[k] for k in FIELDS[:6])
        same = " AND ".join(k+"=?" for k in FIELDS[:6])
        changed = db.execute(f"SELECT send_ns FROM imu WHERE continuity=? AND NOT ({same}) ORDER BY id DESC LIMIT 1", (epoch,*sign)).fetchone()
        start = db.execute("SELECT send_ns FROM imu WHERE continuity=? AND send_ns>? ORDER BY id LIMIT 1",
                           (epoch,changed[0] if changed else 0)).fetchone()[0]
    else:
        epoch, ts, rx, tr, sign, start = 0, 0, 0, -1, None, 0
    for raw in pending_shards:
        with db, gzip.open(raw,'rb') as fp:
            for line_no,line in enumerate(fp,1):
                if b'"latentos/imu"' not in line[:170]:continue
                unix, mono, topic, wire=json.loads(line)
                if topic!="latentos/imu":continue
                stream=io.BytesIO(bytes.fromhex(wire))
                m=TYPES[topic].decode(stream)
                t=m.send_time_ns
                if stream.read(1) or m.schema_version!=m.SCHEMA_VERSION or t<=0 or any(
                    part.send_time_ns!=t for part in (m.acceleration,m.angular_velocity,m.quaternion)):
                    raise ValueError(f"Invalid IMU message at {raw}:{line_no}")
                val=values("imu",plain(m))
                trans=at(mono)
                discontinuous = (trans!=tr or trans<0 or t<=ts or t-ts>10*NS or mono<rx or mono-rx>20*NS
                                 or bisect.bisect_right(bounds,rx)!=bisect.bisect_right(bounds,mono))
                if discontinuous:epoch+=1
                good=all(math.isfinite(v) for v in val)
                cur=tuple(val[:6])
                if discontinuous or cur!=sign:start=t
                frozen=(t-start>=100*NS)
                if frozen and ts-start<100*NS:
                    db.execute("UPDATE imu SET frozen=1 WHERE continuity=? AND send_ns>=?",(epoch,start))
                db.execute("""INSERT INTO imu(shard,line,send_ns,host_rx_unix_ns,host_rx_mono_ns,transport,
                              continuity,frozen,ax,ay,az,wx,wy,wz,qx,qy,qz,qw) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                           (raw.name,line_no,t,unix,mono,trans,epoch,int(frozen or not good),*val))
                ts,rx,tr,sign=t,mono,trans,cur
            db.execute("INSERT INTO shards VALUES(?)",(raw.name,))

def add_frames(at):
    counts=0
    cursors={r[0]:r[1] for r in db.execute("SELECT path,byte_pos FROM cursors")}
    for idx in sorted(VIDEO.glob("video*/*.jsonl")):
        if not idx.stem.isdecimal():continue
        source=idx.with_suffix(".mjpg")
        key=str(idx.relative_to(VIDEO))
        byte_pos=cursors.get(key,0)
        if not source.is_file() or idx.stat().st_size==byte_pos:continue
        if idx.stat().st_size<byte_pos:raise ValueError("Image index truncated: "+key)
        size=source.stat().st_size
        with db,idx.open('rb') as fp:
            fp.seek(byte_pos)
            while True:
                line=fp.readline()
                if not line.endswith(b'\n'):break
                m=json.loads(line)
                if m["offset_bytes"]+m["length_bytes"]>size:break
                if m['length_bytes']<0 or m['offset_bytes']<0:raise ValueError("Invalid frame bounds")
                if not m['length_bytes']:
                    db.execute("INSERT INTO empty_frame_records VALUES(?,?,?,?)",
                               (key,byte_pos,line.decode().strip(),"driver returned empty buffer"))
                    byte_pos=fp.tell()
                    continue
                initial="damaged_video_frame" if not m.get("jpeg_markers") or m["v4l2_flags"] & 0x40 else "pending"
                cols=['offset_bytes','length_bytes','sequence','epoch','boot_id','v4l2_flags','v4l2_mono_ns',
                      'board_unix_ns','clock_uncertainty_ns','host_rx_unix_ns','host_rx_mono_ns']
                db.execute("""INSERT INTO frames(camera,mjpg_file,offset_bytes,length_bytes,sequence,camera_epoch,
                boot_id,v4l2_flags,v4l2_mono_ns,board_unix_ns,clock_uncertainty_ns,host_rx_unix_ns,host_rx_mono_ns,
                transport,metadata_json,status) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                  (idx.parent.name,str(source.relative_to(VIDEO)),*[m[k] for k in cols],at(m['host_rx_mono_ns']),line.decode().strip(),initial))
                byte_pos=fp.tell()
                counts+=1
            db.execute("INSERT OR REPLACE INTO cursors VALUES(?,?)",(key,byte_pos))
    return counts

def match_rows(final):
    latest=db.execute("SELECT host_rx_mono_ns FROM imu ORDER BY id DESC LIMIT 1").fetchone()
    if not latest:return
    def nullable(r):return r["id"] if r else None
    output=[]
    for f in db.execute("SELECT id,transport,host_rx_mono_ns,board_unix_ns,v4l2_flags,boot_id,clock_uncertainty_ns FROM frames WHERE status='pending' ORDER BY id"):
        fid, tr, host, t, flags, boot, uncertainty = f
        l=r=near=delta=None
        if t is None or not boot or flags & 0xe000 != 0x2000:
            status="no_source_clock"
        elif uncertainty is None or not 0<=uncertainty<=NS:status="camera_clock_anchor_uncertain"
        elif tr<0:status="transport_down"
        else:
            l=db.execute("SELECT id,send_ns,host_rx_mono_ns,continuity FROM imu WHERE transport=? AND send_ns<=? ORDER BY send_ns DESC LIMIT 1",(tr,t)).fetchone()
            r=db.execute("SELECT id,send_ns,host_rx_mono_ns,continuity FROM imu WHERE transport=? AND send_ns>=? ORDER BY send_ns ASC LIMIT 1",(tr,t)).fetchone()
            if (not l or not r) and (not final and latest[0]<=host+2_000*NS):
                continue
            if not l or not r:status="outside_imu_coverage"
            elif l['continuity']!=r['continuity'] or not 0<=r['send_ns']-l['send_ns']<=10*NS:
                status="imu_gap"
            elif max(abs(z['host_rx_mono_ns']-host) for z in (l,r))>2_000*NS:
                status="ambiguous_clock_or_host_lag"
            else:
                near=min((l,r),key=lambda z:abs(z['send_ns']-t))
                delta=near['send_ns']-t
                status="matched"
        output.append((status,nullable(l),nullable(r),nullable(near),delta,fid))
    with db:db.executemany("UPDATE frames SET status=?,left_id=?,right_id=?,nearest_id=?,nearest_minus_frame_ns=? WHERE id=?",output)

def summary():
    result={"session":str(SESSION),"checked_host_unix_ns":time.time_ns(),"imu_closed_shards":db.execute("select count(*) from shards").fetchone()[0],
            "empty_video_buffers":db.execute("select count(*) from empty_frame_records").fetchone()[0],"cameras":{}}
    for camera,count in db.execute("SELECT camera,count(*) FROM frames GROUP BY camera"):
        group={r[0]:r[1] for r in db.execute("SELECT match_status,count(*) FROM frame_imu WHERE camera=? GROUP BY match_status",(camera,))}
        absns=[row[0] for row in db.execute("SELECT abs(nearest_minus_frame_ns) FROM frame_imu WHERE camera=? AND match_status='matched' ORDER BY id DESC LIMIT 4096",(camera,))]
        result["cameras"][camera]={"indexed":count,"counts":group,"recent_matched_sample_count":len(absns),
            "recent_abs_delta_median_ms":statistics.median(absns)/NS if absns else None,
            "recent_abs_delta_max_ms":max(absns)/NS if absns else None}
    tmp=DIR/"实时核对.json.tmp";tmp.write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    tmp.replace(DIR/"实时核对.json")

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--follow",action='store_true')
    follow=parser.parse_args().follow
    with (DIR/".index.lock").open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        stop_since=None
        next_summary=0
        while True:
            final=json.loads((SESSION/"capture.json").read_text())['state'] in ('completed','incomplete','failed','no_data')
            at,bounds=session_clocks()
            add_imu(at,bounds)
            added=add_frames(at)
            match_rows(final)
            if time.monotonic() >= next_summary or final or not follow:
                summary()
                next_summary=time.monotonic()+6
            if not follow:break
            if final:
                if stop_since is None or added:stop_since=time.monotonic()
                if time.monotonic()-stop_since>=10:break
            time.sleep(2)
    db.close()
if __name__=="__main__":main()
