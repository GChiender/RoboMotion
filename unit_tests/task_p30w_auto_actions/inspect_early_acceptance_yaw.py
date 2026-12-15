from pathlib import Path
import json,gzip,hashlib,struct,collections,math,sys,io
sys.path.insert(0,str(Path(__file__).resolve().parents[2] / 'Tools/p30w_motion'))
from auto_action_data import _motion_codec
codec=_motion_codec()
root=(Path.home() / 'Workspace/RoboDog/实验')
files=sorted(q for q in root.glob('P30W*/**/telemetry.jsonl.gz') if q.parts and q.relative_to(root).parts[0].startswith(('P30W_自动入库','P30W_复测','P30W_can3_相机')))
topics=['latentos/mc/se2_velocity_command','latentos/main/mc/debug_se2_velocity_raw','latentos/main/mc/debug_se2_velocity_smoothed']
seen_files={}; buckets={k:{} for k in topics}; summary={};same_file_count=0; discrepancies=[]
for p in files:
 group='/'.join(p.relative_to(root).parts[:-2])
 d=summary.setdefault(group,dict(files=0,unique_compressed_files=0,declared={k:0 for k in topics},n={k:0 for k in topics},max_abs={k:[0.0]*3 for k in topics}))
 d['files']+=1
 declared=json.loads((p.parent/'channels.json').read_text())['frames']
 raw=p.read_bytes(); sha=hashlib.sha256(raw).hexdigest()
 d['unique_compressed_files']+=int(sha not in seen_files)
 if sha in seen_files: same_file_count+=1
 seen_files.setdefault(sha,[]).append(str(p.relative_to(root)))
 raw=gzip.decompress(raw)
 for topic in topics:
  key=('"'+topic+'"').encode(); pos=0;n=0;d['declared'][topic]+=declared.get(topic,0)
  peaks=d['max_abs'][topic]
  while True:
   i=raw.find(key,pos)
   if i<0:break
   j=raw.find(b'\n',i)
   if j<0: raise ValueError('unterminated')
   wall,host,act,wire=json.loads(raw[raw.rfind(b'\n',0,i)+1:j]); pos=j+1
   rd=io.BytesIO(bytes.fromhex(wire)); msg=codec.decode(rd);v=(msg.x,msg.y,msg.yaw)
   assert act==topic and msg.schema_version==codec.SCHEMA_VERSION and not rd.read(1) and all(map(math.isfinite,v))
   if msg.send_time_ns in buckets[topic] and buckets[topic][msg.send_time_ns]!=v: raise ValueError((p,topic,msg.send_time_ns))
   buckets[topic][msg.send_time_ns]=v
   for k in range(3):peaks[k]=max(peaks[k],abs(v[k]))
   n+=1
  d['n'][topic]+=n
  if n!=declared.get(topic,0):discrepancies.append([str(p),topic,n,declared.get(topic,0)])
a={}
for k,b in buckets.items():
 a[k]=dict(unique_board_frames=len(b),first_board_ns=min(b),last_board_ns=max(b),max_abs=[max(abs(v[i]) for v in b.values()) for i in range(3)],near_018=sum(abs(v[2]-.18)<=.01 and max(abs(v[0]),abs(v[1]))<=.001 for v in b.values()),nonzero_gt_1e_4=sum(max(map(abs,v))>1e-4 for v in b.values()),exact_nonzero=sum(any(v) for v in b.values()))
print(json.dumps(dict(files=len(files),distinct_files=len(seen_files),byte_identical_duplicates=same_file_count,channels_count_discrepancies=discrepancies,sources=summary,unique_frames=a),ensure_ascii=False,indent=2))
