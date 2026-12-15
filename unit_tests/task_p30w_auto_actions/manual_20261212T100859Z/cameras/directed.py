"""Compare captured frames with a second IMU subscription, without interpolation."""
import argparse
import bisect
import csv
import gzip
import hashlib
import json
import math
import sqlite3
import statistics
import struct
from collections import Counter
from pathlib import Path

MS = 1_000_000


def bracket(times, t):
    left = bisect.bisect_right(times, t) - 1
    right = bisect.bisect_left(times, t)
    return left if left >= 0 else None, right if right < len(times) else None


def select(t, l, r, board_dt, host_dt, seq_dt, frozen):
    if frozen:
        return 'frozen', None
    if not 0 <= board_dt <= 10*MS:
        return 'board_gap', None
    if seq_dt != int(l != r):
        return 'sequence_gap', None
    if host_dt < 0 or host_dt >= 100*MS:
        return 'host_gap', None
    status = 'matched'
    if host_dt > 20*MS:
        if not 2_500_000 <= board_dt <= 7_500_000:
            return 'host_gap', None
        status = 'matched_host_jitter'
    return status, int(t-l > r-t)


def classify_windows(t, windows):
    return [name for name, start, end in windows if start <= t < end]


def read_json(p):
    return json.loads(p.read_bytes())


def sealed(root):
    capture = read_json(root / 'capture.json')
    files = sorted((root / 'raw').glob('*.jsonl.gz'))
    # This subscriber is intentionally three-topic. A silent tail can leave
    # ready=False at close. Retain its incomplete label even after auditing.
    stopped_three = (root.name == '定向遥测实录'
                     and capture['state'] == 'incomplete'
                     and capture.get('reason') == 'owner_or_operator_stop'
                     and capture.get('stop_mono_ns', 0) > 0
                     and not capture['queue_loss_by_topic']
                     and capture['missing_topics'] == ['latentos/mc/se2_velocity_command']
                     and all(capture['frames'][topic] > 0 for topic in
                             ('latentos/imu','latentos/joint_state','latentos/joint_command_mit')))
    if (not (capture['state'] == 'completed' or stopped_three)
            or not files or list((root / 'raw').glob('*.partial'))
            or capture['closed_segments'] != len(files)):
        raise ValueError(f'未封卷 {root}')
    return capture, files


def read_direct(root, meta):
    """Compare all directed IMUs to received datagram timestamps and sequence."""
    capture, files = sealed(root)
    edge = struct.Struct('<BQQQQQQ')
    if meta['edge_struct'] != edge.format or meta['topic_order'][0] != 'latentos/imu':
        raise ValueError('意外边沿格式')
    times, rows, frozen, shared = [], [], set(), {}
    prev = None
    with (root / '接收边沿.bin').open('rb') as ef:
        for p in files:
            with gzip.open(p, 'rb') as f:
                for line, data in enumerate(f, 1):
                    k, seq, send, _, _, wall, rx = edge.unpack(ef.read(edge.size))
                    if k != 0:
                        if k > 2 or b'"latentos/imu"' in data[:150]:
                            raise ValueError('边沿主题错误')
                        continue
                    w, h, topic, text = json.loads(data)
                    wire = bytes.fromhex(text)
                    if (topic != 'latentos/imu' or len(wire) != 132 or wire[:5] != b'LOCD\x01'
                            or wire[16] != 1 or (wall, rx) != (w, h)):
                        raise ValueError('定向原包或接收边沿不匹配')
                    t, a, x,y,z, b, i,j,l, c, *q = struct.unpack_from('<q x q3d x q3d x q4d', wire, 17)
                    sig = (x,y,z,i,j,l)
                    if not (send == t == a == b == c > 0 and all(map(math.isfinite, (*sig,*q)))):
                        raise ValueError('无效定向 IMU')
                    if times and (times[-1] >= t or rows[-1][2] > h):
                        raise ValueError('定向时间倒退')
                    if prev != sig or t-times[-1] > 10*MS or seq != rows[-1][3]+1:
                        start = len(times)
                    prev = sig
                    times.append(t)
                    if t-times[start] >= 100*MS:
                        if len(times)-2 not in frozen:
                            frozen.update(range(start, len(times)))
                        else:
                            frozen.add(len(times)-1)
                    rows.append((p.name,line,h,seq))
                    shared[t] = (*sig,*q)
        if ef.read(1) or len(times) != capture['frames']['latentos/imu'] or not times:
            raise ValueError('边沿或 IMU 数量不一致')
    return times, rows, frozen, shared


def make_pair(frame, ts, rows, frozen):
    t = frame['board_unix_ns']
    left, right = bracket(ts, t)
    out = dict(camera=frame['camera'], epoch=frame['camera_epoch'], sequence=frame['sequence'],
               mjpg_file=frame['mjpg_file'], offset_bytes=frame['offset_bytes'],
               length_bytes=frame['length_bytes'], board_unix_ns=t,
               parent_status=frame['board_match_status'], parent_imu_ns=frame['board_nearest_imu_ns'],
               status='outside_direct', board_interval_ns=None, host_interval_ns=None, seq_step=None)
    for prefix, idx in [('left', left), ('right', right), ('nearest', None)]:
        out[prefix+'_shard'] = rows[idx][0] if idx is not None else None
        out[prefix+'_line'] = rows[idx][1] if idx is not None else None
        out[prefix+'_imu_ns'] = ts[idx] if idx is not None else None
    out['imu_minus_frame_ns'] = None
    if left is None or right is None:
        return out
    dt, dh, ds = ts[right]-ts[left], rows[right][2]-rows[left][2], rows[right][3]-rows[left][3]
    out.update(board_interval_ns=dt, host_interval_ns=dh, seq_step=ds)
    if frame['transport'] < 0 or frame['v4l2_flags'] & 0x40 or frame['v4l2_flags'] & 0xe000 != 0x2000 or not 0 <= frame['clock_uncertainty_ns'] <= MS:
        out['status'] = 'camera_or_clock_invalid'
        return out
    if max(abs(rows[j][2]-frame['host_rx_mono_ns']) for j in (left, right)) > 2000*MS:
        out['status'] = 'host_clock_lag'
        return out
    status, which = select(t, ts[left], ts[right], dt, dh, ds, left in frozen or right in frozen)
    out['status'] = status
    if which is not None:
        j = (left, right)[which]
        out.update(nearest_shard=rows[j][0], nearest_line=rows[j][1], nearest_imu_ns=ts[j],
                   imu_minus_frame_ns=ts[j]-t)
    return out


def describe(frames):
    delta = [abs(f['imu_minus_frame_ns']) for f in frames if f['imu_minus_frame_ns'] is not None]
    times = [f['board_unix_ns'] for f in frames]
    return dict(frames=len(frames), counts=Counter(f['status'] for f in frames),
                board_matched=len(delta), parent_counts=Counter(f['parent_status'] for f in frames),
                nearest_abs_median_ms=statistics.median(delta)/MS if delta else None,
                nearest_abs_max_ms=max(delta)/MS if delta else None,
                first_last_ns=[times[0], times[-1]] if times else None,
                max_frame_interval_ms=max((y-x for x,y in zip(times,times[1:])),default=0)/MS if len(times)>1 else None)


def audit(session, verification, dest, windows):
    d = session / '定向遥测实录'
    c, _ = sealed(session)
    p, meta = read_json(session/'session.json'), read_json(d/'session.json')
    report = read_json(verification)
    dbfile = session/'同步影像/时间对齐/逐帧IMU.sqlite3'
    if (not p['capture_id'] == meta['parent_capture_id'] == report['capture_id']
            or not p['device'] == meta['device'] == 'P30W-C0-HW0D3'
            or meta['boot_id'] != p['boot_id'] or report['session'] != str(session)
            or report['sha256'][str(dbfile.relative_to(session))] != hashlib.sha256(dbfile.read_bytes()).hexdigest()):
        raise ValueError('母场或索引与已核验原件不一致')
    ts, rows, frozen, shared = read_direct(d, meta)
    summary = dict(parent=p['capture_id'], direct=meta['capture_id'], imu=len(ts),
                   board_range_ns=[ts[0], ts[-1]], frozen_imu_count=len(frozen), cameras={},
                   windows={name:dict(start_ns=a,end_ns=b) for name,a,b in windows})
    summary['direct_sealed_state'] = read_json(d/'capture.json')['state']
    db = sqlite3.connect(dbfile.as_uri()+'?mode=ro&immutable=1',uri=True)
    n = 0
    for item in db.execute('SELECT send_ns, ax,ay,az,wx,wy,wz,qx,qy,qz,qw FROM imu WHERE send_ns BETWEEN ? AND ?', (ts[0],ts[-1])):
        if item[0] in shared:
            if item[1:] != shared[item[0]]:
                raise ValueError('同板时两条 IMU 载荷不一致')
            n += 1
    if not n or db.execute('SELECT COUNT(DISTINCT boot_id) FROM frames').fetchone()[0] != 1:
        raise ValueError('无共同时钟证据')
    summary['identical_imu_at_shared_timestamps'] = n
    db.row_factory = sqlite3.Row
    output = []
    for cam in ('video0','video2'):
        frames = []
        for f in db.execute('SELECT * FROM frame_imu_board WHERE camera=? ORDER BY board_unix_ns', (cam,)):
            paired = make_pair(f, ts, rows, frozen)
            paired['windows'] = '|'.join(classify_windows(f['board_unix_ns'],windows))
            frames.append(paired)
        if len(frames) != report['camera'][cam]['frames']:
            raise ValueError('与母场录像帧数不一致')
        summary['cameras'][cam] = describe(frames)
        for name, begin, end in windows:
            summary['windows'][name][cam] = describe([f for f in frames if begin<=f['board_unix_ns']<end])
        output.extend(frames)
    db.close()
    with gzip.open(dest, 'xt', encoding='utf8', newline='') as stream:
        csv_out = csv.DictWriter(stream, fieldnames=list(output[0]))
        csv_out.writeheader()
        csv_out.writerows(output)
    summary['csv_sha256'] = hashlib.sha256(dest.read_bytes()).hexdigest()
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('session',type=Path)
    p.add_argument('verification',type=Path)
    p.add_argument('dest',type=Path)
    p.add_argument('--window', action='append', nargs=3, default=[])
    args = p.parse_args()
    win = [(name,int(a),int(b)) for name,a,b in args.window]
    if any(a>=b for _,a,b in win) or len(set(n for n,_,_ in win)) != len(win):
        p.error('动作窗名称须唯一，起点须早于终点')
    audit(args.session.resolve(strict=True),args.verification,args.dest,win)
