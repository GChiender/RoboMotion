"""Independent read through the archived CSV index and JPEG offsets, no inference imports."""
import numpy as np
from pathlib import Path
import json,sys,gzip,csv,hashlib
from collections import Counter
root=(Path.home() / 'Workspace/RoboDog/实验')
batch='手动双向三圈_20261212T100859Z'
raw=root/'P30W_动作整理'/batch
cam=root/'P30W_运动采集'/batch/'同步影像'
nominal=Path(sys.argv[1])
frames=nominal/'frames.jsonl'
digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert json.loads((nominal/'run.json').read_text())['result_sha256']==digest(frames)
rows=[json.loads(l) for l in frames.read_text().splitlines()]
sensors=['video0','video2']
assert [(d['sequence'],d['camera'])for d in rows]==[(i,c) for i in range(4473,5049)for c in sensors]
with gzip.open(raw/'双路逐帧IMU索引.csv.gz','rt') as f:
    image_index={(r['camera'],int(r['sequence'])):r for r in csv.DictReader(f)}
imu=np.load(raw/'主操作段_原频率.npz')['imu_board_ns']
for d in rows:
    r=image_index[d['camera'],d['sequence']]
    assert d['board_ns']==int(r['board_unix_ns'])
    assert d['causal_imu_index']==np.flatnonzero(imu<=d['board_ns'])[-1]
    assert d['imu_index']==np.argmin(np.abs(imu-d['board_ns']))
    assert d['imu_minus_frame_ns']==int(imu[d['imu_index']])-d['board_ns']
    with (cam/r['mjpg_file']).open('rb') as f:
        f.seek(int(r['offset_bytes']))
        assert hashlib.sha256(f.read(int(r['length_bytes']))).hexdigest()==d['sha256']
    assert d['people']==len(d['occupancy']) and d['near']==d['occupancy'].count('near_in_lane')
    assert d['uncertain']==d['occupancy'].count('uncertain')
    assert d['alarm'] or not (d['near'] or d['uncertain'])
    assert bool(d['alarm_reasons'])==d['alarm']
    assert d['pair_ms']>0 and d['decode_ms']>0
    if len(sys.argv)>2:assert d.keys()==set('camera segment idx pts board_ns host_rx_mono_ns sequence imu_index causal_imu_index imu_minus_frame_ns dequeue_age_ns sha256 pair_ms decode_ms fallback ego_valid people near uncertain occupancy alarm alarm_reasons kind'.split())
def quant(x):
    return [round(float(v),4) for v in np.percentile(x,[0,50,95,100])]
assert all(a['pair_ms']==b['pair_ms'] for a,b in zip(rows[::2],rows[1::2]))
stats={}
for sensor in sensors:
    part=[d for d in rows if d['camera']==sensor]
    stats[sensor]={k:sum(bool(d[k])for d in part)for k in ('alarm','people','near','uncertain','fallback','ego_valid')}
    stats[sensor]['statuses']=Counter(s for d in part for s in d['occupancy'])
    stats[sensor]['reasons']=Counter(s for d in part for s in d['alarm_reasons'])
    stats[sensor]['kind']=Counter(s['kind'] for s in part)
pairs=list(zip(rows[::2],rows[1::2]))
stats.update(alarm_pairs=sum(a['alarm'] or b['alarm'] for a,b in pairs),
    pairs_with_people=sum(bool(a['people'] or b['people']) for a,b in pairs),
    pairs_near=sum(bool(a['near'] or b['near']) for a,b in pairs),
    pairs_uncertain=sum(bool(a['uncertain'] or b['uncertain']) for a,b in pairs),
    pair_skew_ms=quant([abs(a['board_ns']-b['board_ns'])/1e6 for a,b in pairs]),
    decode_ms=quant([d['decode_ms'] for d in rows[::2]]),
    inference_ms=quant([d['pair_ms'] for d in rows[::2]]),
    total_ms=quant([d['decode_ms']+d['pair_ms'] for d in rows[::2]]),
    outside100=sum(d['decode_ms']+d['pair_ms']>100 for d in rows[::2]),
    dequeue_ms=quant([d['dequeue_age_ns']/1e6 for d in rows]),
    abs_nearest_imu_ms=quant([abs(d['imu_minus_frame_ns'])/1e6 for d in rows]),
    future_imu=sum(d['imu_minus_frame_ns']>0 for d in rows),
    causal_imu_ms=quant([(d['board_ns']-imu[d['causal_imu_index']])/1e6 for d in rows]),
    frames=len(rows),unique_jpeg=len(set(d['sha256']for d in rows)))
if len(sys.argv)>2:
    again=[json.loads(l)for l in (Path(sys.argv[2])/'frames.jsonl').read_text().splitlines()]
    clean=lambda d:{k:v for k,v in d.items() if k not in ('decode_ms','pair_ms')}
    stats['repeat_match']=sum(clean(a)==clean(b) for a,b in zip(rows,again,strict=True))
print(json.dumps(stats,indent=2))
