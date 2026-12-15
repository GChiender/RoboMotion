import gzip, json, collections, sys, cv2, numpy as np
from pathlib import Path
r={}
for path in map(Path,['长时验收','全量联采验收/telemetry','重连验收/telemetry']):
 cnt=collections.Counter();last=None;gap=0;seg=[]
 for file in sorted(path.glob('*/channels.json')):
  a=json.loads(file.read_text()); c=collections.Counter();z=collections.Counter()
  for b in gzip.open(file.parent/'telemetry.jsonl.gz'):
   t,m,k,h=json.loads(b)
   if last:gap=max(gap,m-last)
   last=m;c[k]+=1;z[k]+=len(h)//2
  assert c==a['frames'] and z==a['bytes'] and not a['omitted']
  cnt+=c;seg.append(sum(c.values()))
 r[str(path)]={'frames':sum(cnt.values()),'topics':len(cnt),'counts':cnt,'segment_counts':seg,'longest_any_receive_interval_ms':gap/1e6}
 print(path,sum(cnt.values()),len(cnt),cnt['latentos/imu'],cnt['latentos/joint_state'],gap/1e6,[(k,n) for k,n in cnt.items() if k.endswith('/event')])
for p in ['双相机验收','全量联采验收/video','重连验收/video']:
 path=Path(p);summary=json.loads((path/'summary.json').read_text())
 for channel in ['video0','video2']:
  total=0
  for idx in sorted((path/channel).glob('*.jsonl')):
   with idx.with_suffix('.mjpg').open('rb') as f:
    for l in idx.read_text().splitlines():
     t,m,offset,size=json.loads(l);assert f.tell()==offset
     v=f.read(size);img=cv2.imdecode(np.frombuffer(v,np.uint8),cv2.IMREAD_COLOR)
     assert len(v)==size and img.shape==(720,1280,3);total+=1
    assert not f.read(1)
  assert total==summary[channel]['frames']
  print(p,channel,total)
 r[p]=summary
for p in ['全量联采验收/can','重连验收/can','CAN分段验收']:
 path=Path(p);info=json.loads((path/'summary.json').read_text())
 counts=collections.Counter();errors=collections.Counter();jump=[]
 for file in sorted(path.glob('can-*.log.gz')):
  with gzip.open(file,'rt') as f:
   for row in f:
    t,bus,payload=row.split();counts[bus]+=1
    if payload.startswith("2000"):errors[bus]+=1
    if payload.startswith("310#"):jump.append(row.strip())
 assert counts==info["frames"] and errors==collections.Counter(info['error_frames'])
 print(p,counts,errors,len(jump));r[p]=dict(info,exceptions_310=jump)
Path('长时核验.json').write_text(json.dumps(r,indent=2,ensure_ascii=False)+'\n')
