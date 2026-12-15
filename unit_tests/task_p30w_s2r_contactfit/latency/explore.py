from s2r_transfer import sessions as s
import numpy as np,struct,gzip,json
import joint_response as jr
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
def trial(record):
 tag,file,at,kp=record.split();at=int(at)
 name=tag+str(int(file.split('.')[0]))
 p=s.BASE/'P30W_运动采集'/s.SOURCES[tag[0]][0]
 if len(tag)>1:p=p/'定向遥测实录'
 T={k:[] for k in s.LIMIT}
 with gzip.open(p/'raw'/(file+'.gz')) as f:
  for line in f:
   a,h,topic,payload=json.loads(line)
   kind=s.TOPICS.get(topic)
   if kind not in T:continue
   wire=bytes.fromhex(payload)
   t=struct.unpack_from('<q',wire,17)[0]
   if t<at-200000000 or t>=at+200000000:continue
   T[kind].append((t,h,s.decode(kind,wire)[1]))
 if not all(T.values()):return [name,'empty']
 w={'joint_names':s.NAMES}
 for k,L in T.items():
  t,h,z=map(np.array,zip(*L));w[k]=z;w[k+'_send_ns']=t;w[k+'_mono_ns']=h;w[k+'_fields']=s.FIELDS[k].split()
 t=w['target_send_ns'];u=w['target'][:,:,:6]
 i=t.searchsorted(at)
 if not i:return [name,'no pre']
 ch=np.flatnonzero(np.any(np.diff(u,axis=0)!=0,axis=(1,2)))+1
 near=ch.searchsorted(i)
 evt=dict(changes=[dict(joint=j,field='position',send_ns=at)for j in s.NAMES])
 r=jr.estimate_response(w,evt)
 return [name,at,(u[i-1,0,3],u[i,0,3]),round((at-t[0])/1e6),[round((t[j]-at)/1e6)for j in ch[max(near-2,0):near+5]],*[len(s.gaps(k,w[k+'_send_ns'],w[k+'_mono_ns']))for k in T],dict(Counter(q['real']['status']for q in r['joints'])),[q['joint'][:6]for q in r['joints']if q['real']['status']=='estimated']]
if __name__=='__main__':
 with ProcessPoolExecutor(5)as P:
  for v in P.map(trial,[k for k in Path(__file__).with_name('probe.log').read_text().splitlines()if len(k.split())==4 and '000001.jsonl'not in k]):print(*v)
