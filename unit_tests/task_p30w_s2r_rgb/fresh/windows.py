"""Verify V10 replay source isolation, report repeated anonymous semantic outputs by turn."""
import hashlib,json,sys,gzip,csv,itertools
from pathlib import Path
import numpy as np
root=(Path.home() / 'Workspace/RoboDog/实验')
raw=root/'P30W_动作整理/手动双向三圈_20261212T100859Z'
f=Path(sys.argv[1])
legacy=root/'P30W双RGB_20261211/v10/predictions.jsonl.gz'
assert hashlib.sha256(legacy.read_bytes()).hexdigest()=='770a5280a47728896a92acd5faa66914a4d067e015c7a9a8ad3892246bdf2b38'
source=[json.loads(l) for l in (f/'frames.jsonl').read_text().splitlines()]
with gzip.open(legacy) as fp:old=[json.loads(l) for l in fp]
assert len(old)==4222 and not ({d['sha256'] for d in old}&{d['sha256'] for d in source})
z=np.load(raw/'主操作段_原频率.npz')
assert all(z['imu_host_mono_ns'][r['causal_imu_index']]<=r['host_rx_mono_ns'] for r in source)
summary=[]
for j,(a,b) in enumerate(z['turn_command_board_ns']):
    win=[r for r in source if a<=r['board_ns']<b]
    summary.append([j+4,int(a),int(b),len(win),sum(x['alarm'] for x in win),sum(x['near']>0 for x in win),sum(x['uncertain']>0 for x in win)])
assert [r[3] for r in summary]==[201,206,200,198]
pairs=list(zip(source[::2],source[1::2]))
spans=[]
for alarm,group in itertools.groupby(pairs,lambda p:any(d['alarm'] for d in p)):
    seq=list(group)
    first=max(r['board_ns'] for r in seq[0]);last=max(r['board_ns'] for r in seq[-1])
    spans.append([seq[0][0]['sequence'],seq[-1][0]['sequence'],int(alarm),len(seq),first,last,(last-first)/1e6])
negative=[r for r in spans if not r[2]]
assert sum(r[3] for r in negative)==45 and len(negative)==17 and all(r[3]<=2 for r in negative[1:])
print('longest post-alert negative span',max(r[-1] for r in negative[1:]))
for path,title,values in [('告警连续段.csv',['首序号','末序号','双路任一告警','对数','首对较晚板时ns','末对较晚板时ns','首末跨度ms'],spans),
       ('转向分窗.csv',['动作号','起点板时ns','终点板时ns','图像帧数','告警帧数','明确近段帧数','近段不确定帧数'],summary)]:
    with (f/path).open('x',encoding='utf-8-sig',newline='') as fp:
        w=csv.writer(fp);w.writerow(title);w.writerows(values)
print(summary)
