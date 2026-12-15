#!/usr/bin/python3
"""在独立 SQL 视图中恢复板端连续、仅因主机接收抖动被严格剔除的帧。"""
import argparse
import bisect
import csv
import fcntl
from functools import lru_cache
import gzip
import io
import json
import math
from pathlib import Path
import sqlite3
import statistics
import sys
import time

D = Path(__file__).resolve().parent
S = D.parent.parent
root = next(p for p in S.parents if (p/'Tools/p30w_motion').is_dir())
sys.path.insert(0, str(root/'Tools/p30w_motion'))
from prepare import TYPES, plain, values
fields = 'ax ay az wx wy wz qx qy qz qw'.split()
db = sqlite3.connect(D/'逐帧IMU.sqlite3',timeout=20)
db.row_factory = sqlite3.Row
db.executescript("""
CREATE TABLE IF NOT EXISTS imu_gap_board_review(
 frame_id INTEGER PRIMARY KEY, verdict TEXT NOT NULL, board_nearest_id INTEGER,
 checked_host_unix_ns INTEGER NOT NULL, method TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS frames_transport_boot ON frames(transport,boot_id);
""")
select_values=', '.join('n.'+k+' AS board_'+k for k in fields)
db.execute('''CREATE VIEW IF NOT EXISTS frame_imu_board AS
 WITH classified AS (
 SELECT f.id,f.match_status,CASE
   WHEN f.match_status='matched' THEN 'matched'
   WHEN f.match_status='imu_gap' AND audit.verdict='native_adjacent_host_jitter'
        AND l.frozen=0 AND r.frozen=0 AND f.boot_id IS NOT NULL
        AND NOT EXISTS(SELECT 1 FROM frames a WHERE a.transport=f.transport AND a.boot_id<>f.boot_id)
      THEN 'matched_host_jitter'
   ELSE f.match_status END AS board_match_status,
 audit.verdict AS review_reason, audit.board_nearest_id AS reviewed_nearest_id
 FROM frame_imu f LEFT JOIN imu l ON l.id=f.left_id LEFT JOIN imu r ON r.id=f.right_id
 LEFT JOIN imu_gap_board_review audit ON audit.frame_id=f.id)
 SELECT f.*,c.board_match_status,c.review_reason,
 l.shard AS previous_imu_shard,l.line AS previous_imu_line,
 r.shard AS next_imu_shard,r.line AS next_imu_line,
 r.send_ns-l.send_ns AS imu_board_interval_ns,
 r.host_rx_mono_ns-l.host_rx_mono_ns AS imu_host_interval_ns,
 n.id AS board_nearest_id,n.send_ns AS board_nearest_imu_ns,
 n.send_ns-f.board_unix_ns AS board_nearest_minus_frame_ns,
 n.shard AS board_nearest_raw_shard,n.line AS board_nearest_raw_line,'''+select_values+'''
 FROM frame_imu f JOIN classified c ON c.id=f.id
 LEFT JOIN imu l ON l.id=f.left_id LEFT JOIN imu r ON r.id=f.right_id
 LEFT JOIN imu n ON n.id=CASE WHEN c.board_match_status='matched' THEN f.nearest_id
 WHEN c.board_match_status='matched_host_jitter' THEN c.reviewed_nearest_id END''')
db.commit()

def journal(name):
    with (S/name).open('rb') as f:return [json.loads(s) for s in f if s.endswith(b'\n')]

@lru_cache(maxsize=4)
def raw_imu(shard):
    rows={}
    with gzip.open(S/'raw'/shard,'rb') as f:
        for n,line in enumerate(f,1):
            if b'"latentos/imu"' not in line[:170]:continue
            row=json.loads(line)
            if row[2]=='latentos/imu':rows[n]=row
    return sorted(rows),rows

def verify_raw(row):
    lines,raw=raw_imu(row['shard'])
    unix,mono,k,wire=raw[row['line']]
    assert unix==row['host_rx_unix_ns'] and mono==row['host_rx_mono_ns']
    buf=io.BytesIO(bytes.fromhex(wire));m=TYPES[k].decode(buf)
    assert not buf.read(1) and m.schema_version==m.SCHEMA_VERSION
    assert all(val.send_time_ns==m.send_time_ns for val in (m.quaternion,m.acceleration,m.angular_velocity))
    val=values('imu',plain(m))
    assert m.send_time_ns==row['send_ns'] and all(math.isfinite(x) for x in val)
    assert val==[row[k] for k in fields]
    return lines

def assess(f, bound, transport_times, transport_state, verified_boot):
    l=db.execute('SELECT * FROM imu WHERE id=?',(f['left_id'],)).fetchone()
    r=db.execute('SELECT * FROM imu WHERE id=?',(f['right_id'],)).fetchone()
    if not l or not r:return 'missing_imu_bracket',None
    dt=r['send_ns']-l['send_ns'];dh=r['host_rx_mono_ns']-l['host_rx_mono_ns']
    if not (0<dt<=7_500_000):return 'board_interval_outside_nominal',None
    if dt<2_500_000:return 'board_interval_outside_nominal',None
    if not (20_000_000<dh<100_000_000):return 'other_host_or_signal_boundary',None
    if l['frozen'] or r['frozen']:return 'frozen_or_invalid_imu',None
    if r['id']!=l['id']+1 or r['continuity']!=l['continuity']+1:return 'nonadjacent_continuity',None
    c=int(f['host_rx_mono_ns']);lo=min(c,l['host_rx_mono_ns']);hi=max(c,r['host_rx_mono_ns'])
    if hi-lo>2_000_000_000 or bisect.bisect_right(bound,lo)!=bisect.bisect_right(bound,hi):return 'recorded_event_or_host_lag',None
    tr=f['transport']
    if tr<0 or not l['transport']==r['transport']==tr:return 'different_ssh_epoch',None
    for host in (lo,hi):
        i=bisect.bisect_right(transport_times,host)-1
        if i<0 or transport_state[i]!=tr:return 'different_ssh_epoch',None
    if verified_boot.get(tr)!={f['boot_id']} or not f['boot_id']:return 'boot_context_unknown',None
    meta=json.loads(f['metadata_json']);t=f['board_unix_ns']
    if not (meta['jpeg_markers'] and meta['v4l2_flags'] & 0xe000==0x2000 and not meta['v4l2_flags'] & 0x40
         and isinstance(t,int) and t==meta['v4l2_mono_ns']+meta['clock_offset_ns']
         and 0<=meta['clock_uncertainty_ns']<=1_000_000 and l['send_ns']<=t<=r['send_ns']):
        return 'source_timestamp_ineligible',None
    left_lines,right_lines=verify_raw(l),verify_raw(r)
    if l['shard']==r['shard']:
        pos=bisect.bisect_right(left_lines,l['line'])
        if pos>=len(left_lines) or left_lines[pos]!=r['line']:return 'nonadjacent_native_imu',None
    elif not (int(l['shard'].split('.')[0])+1==int(r['shard'].split('.')[0]) and l['line']==left_lines[-1] and r['line']==right_lines[0]):
        return 'nonadjacent_native_imu',None
    near=min([l,r],key=lambda row:abs(row['send_ns']-t))
    return 'native_adjacent_host_jitter',near['id']

def review():
    pending=db.execute("""SELECT f.* FROM frames f LEFT JOIN imu_gap_board_review a ON a.frame_id=f.id
    WHERE f.status='imu_gap' AND a.frame_id IS NULL ORDER BY f.id""").fetchall()
    if not pending:return
    ts=journal('tunnel.jsonl'); ti=[x['host_mono_ns'] for x in ts];tr=[x['host_mono_ns'] if x['event']=='ssh_up' else -1 for x in ts]
    bs=sorted(x['host_mono_ns'] for x in journal('events.jsonl') if x['event'] in ('capture_stop','transport_down','transport_up')
              or (x.get('topic')=='latentos/imu' and x['event'] in ('topic_silent','topic_resumed','queue_loss')))
    boots={}
    for a,b in db.execute("SELECT DISTINCT transport,boot_id FROM frames"):boots.setdefault(a,set()).add(b)
    updates=[]
    for f in pending:
        verdict,n=assess(f,bs,ti,tr,boots)
        updates.append((f['id'],verdict,n,time.time_ns(),'adjacent_native_imu_v1'))
    with db:db.executemany('INSERT INTO imu_gap_board_review VALUES(?,?,?,?,?)',updates)

def proof():
    baseline=json.loads((D/'双路60秒匹配回读.json').read_text());bounds=baseline['board_interval_ns']
    clause='WHERE board_unix_ns BETWEEN ? AND ?'
    rows=list(db.execute(f'SELECT * FROM frame_imu_board {clause} ORDER BY id',bounds))
    detail=[]
    stats={}
    for k in ('video0','video2'):
        subset=[r for r in rows if r['camera']==k]; counts={}
        delta=[]
        for r in subset:
            st=r['board_match_status'];counts[st]=counts.get(st,0)+1
            if st in ('matched','matched_host_jitter'):delta.append(abs(r['board_nearest_minus_frame_ns'])/1e6)
            if r['match_status']=='imu_gap':
                keys='camera mjpg_file offset_bytes sequence boot_id camera_epoch transport match_status board_match_status review_reason board_unix_ns previous_imu_ns next_imu_ns previous_imu_shard previous_imu_line next_imu_shard next_imu_line imu_board_interval_ns imu_host_interval_ns board_nearest_imu_ns board_nearest_minus_frame_ns'.split()
                detail.append({c:r[c] for c in keys})
        stats[k]={'frames':len(subset),'classes':counts,'median_abs_ms':statistics.median(delta),
                  'p95_abs_ms':__import__('numpy').percentile(delta,95),'max_abs_ms':max(delta)}
    assert all(baseline['cameras'][k]['saved_frames']==v['frames'] and baseline['cameras'][k]['matched']==v['classes'].get('matched',0) for k,v in stats.items())
    (D/'板端60秒补配核验.json').write_text(json.dumps({'session':str(S),'board_interval_ns':bounds,'cameras':stats,'rechecked_edges':detail,
      'same_boot_basis':'Real IMU payload has no boot_id. Pinned uninterrupted SSH real-board identity; both image drivers report a unique common boot ID in this transport epoch. Monotone adjacent native IMU timestamps checked against camera board clock.',
      'thresholds':'board bracket 2.5–7.5 ms; receive gap >20 and <100 ms; raw adjacent, no event cut, freeze or reboot; nearest sample signed by IMU minus frame.'},ensure_ascii=False,indent=2)+'\n')
    with (D/'严格剔除帧板端复核.csv').open('w',encoding='utf-8-sig',newline='') as fp:
      writer=csv.DictWriter(fp,fieldnames=detail[0].keys());writer.writeheader();writer.writerows(detail)
    print(json.dumps(stats),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--follow',action='store_true'); p.add_argument('--proof',action='store_true');args=p.parse_args()
    with (D/'.board-index.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);last=None
        while True:
            review()
            if args.proof:proof();args.proof=False
            if not args.follow:break
            finished=json.loads((S/'capture.json').read_text())['state'] in ('completed','incomplete','failed','no_data')
            if finished and last is None:last=time.monotonic()
            if last is not None and time.monotonic()-last>25:break
            time.sleep(3)
    db.close()
