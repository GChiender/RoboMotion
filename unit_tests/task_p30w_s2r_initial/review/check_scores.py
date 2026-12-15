from pathlib import Path
from collections import defaultdict
import numpy as np,json,sys,csv,hashlib
from s2r_initial import state as s
*paths,d=map(Path,sys.argv[1:]);paths=tuple(paths)
def tab(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def load(p):return json.loads(p.read_text())
def check(x,y):np.testing.assert_allclose(float(x),y,atol=1e-8,rtol=1e-10)
def rms(v):return np.linalg.norm(v)/np.sqrt(v.size)
def yaw(q):
 x,y,z,w=np.transpose(q / np.linalg.norm(q,axis=1)[:,None])
 return np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
def vertical(q):
 x,y,z,w=np.transpose(q / np.linalg.norm(q,axis=1)[:,None])
 return np.stack([2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)],1)
def key(x,label):
 return (x['source'],x.get('segment'),x.get('model'),x.get('tag'),x.get('history'),x.get('horizon'))
def group(j):
 a=d/j
 bounded=j=='有界自主'
 main=j=='复验'
 rows=tab(a/('复验.csv' if bounded else '轨迹.csv' if main else '对照.csv'))
 files=rows if bounded else load(a/('原始索引.json' if main else '文件.json'))
 axes=tab(a/('分轴.csv' if j=='双向复验' else '逐轴.csv'))
 vals=defaultdict(dict)
 for z in axes:vals[key(z,j)][z['joint']]=z
 scored=0
 for f in files:
  fp=a/f['file']
  assert f['sha256']==hashlib.sha256(fp.read_bytes()).hexdigest()
  z=dict(np.load(fp));t=z['board'];v=z['sim'];mit=z['sim_mit' if main else 'mit']
  src=f['source'] if not main else f['tag'][:2] if f['tag'].startswith('D') else f['tag']
  raw,b=s.source(paths,src)
  names=list(raw['joint_names'])
  axis=np.array([list(z['axis_names']).index(q) for q in names])
  wheels=np.array([q.endswith('foot_joint') for q in names])
  cols=np.where(wheels,26,10)+axis
  obs=raw['state'][raw['state_board_ns'].searchsorted(t,'right')-1]
  truth=np.where(wheels[None,:],obs[:,:,1],obs[:,:,0]);err=v[:,cols]-truth
  imu=raw['imu'][raw['imu_board_ns'].searchsorted(t,'right')-1]
  g=v[:,7:10]-imu[:,3:6]
  q=v[:,[4,5,6,3]];q2=imu[:,6:10]
  tilt=np.degrees(np.arccos(np.clip(np.sum(vertical(q)*vertical(q2),axis=1),-1,1)))
  dy=np.degrees(yaw(q)-yaw(q2));dy-=dy[0]
  tar=raw['target'][raw['target_board_ns'].searchsorted(t[1:],'right')-1,:,:2]
  mc=mit[1::2,axis,:2]-tar
  if bounded:records=[f]
  else:
   records=[r for r in rows if r['model']==f['model'] and r['segment']==(f['tag'] if main else f['segment']) and r['age']==('2000' if main else str(f['age'])) and (main or f['tag']==r['tag'])]
  assert len(records)
  for r in records:
   scored+=1
   if bounded:i,h=0,len(t)
   else:
    i=t.searchsorted(int(r['start_ns' if main else 'first_ns']))
    h=t.searchsorted(int(r['through_ns' if main else 'last_ns']),'right')
    assert h-i==int(r['samples'])
    cm=mc[max(0,i-1):h-1]
    check(r['mit_leg'],rms(cm[:,~wheels,0]))
    check(r['mit_wheel'],rms(cm[:,wheels,1]))
   metrics=dict(leg=rms(err[i:h,~wheels]),wheel=rms(err[i:h,wheels]),gyro=rms(g[i:h]),tilt=rms(tilt[i:h]),yaw=rms(dy[i:h]))
   axis_err=np.linalg.norm(err[i:h],axis=0)/np.sqrt(h-i)
   limits=np.where(wheels,.15,.02)
   check(r['axes'],(axis_err<=limits).sum())
   for nm,u in zip(names,axis_err):
    y=vals[key(r,j)][nm];check(y['rmse' if j!='双向复验' else 'error'],u)
    assert int(y['passed'])==int(u<=float(y['limit']))
   if bounded:
    imu_t=raw['imu_board_ns']; ref=np.interp(t-t[0],imu_t-t[0],yaw(raw['imu'][:,6:10]))
    delta=np.degrees(yaw(q)-ref);delta-=delta[0]
    check(r['causal_yaw'],metrics['yaw']);metrics['yaw']=rms(delta)
    score=metrics['leg']/.05+metrics['wheel']/2+metrics['gyro']/.2+metrics['tilt']+1.5*metrics['yaw']/4+.35*max(axis_err/limits)/15+1e4*(1-int(r['stable']))
    check(r['score'],score)
   for m,v0 in metrics.items():
    if abs(float(r[m])-v0)>1e-8:print(f,m,r[m],v0)
    check(r[m],v0)
 print(j,'trajectories',len(files),'metrics',scored,'axes',len(axes),flush=True)
 assert scored*16==len(axes)
for j in ['复验','双向复验','有界自主']:group(j)
def params(r):return tuple(float(r[v]) for v in ('loss','loss_diff','hip','hip_diff','drag','drag_diff'))
lo=d/'双向拟合'
vals=defaultdict(list)
for r in tab(lo/'搜索.csv'):
 m={k:float(v) for k,v in r.items() if k!='turn'}
 c=(m['leg']/.04+m['wheel']/2+m['gyro']/.2+m['tilt']+m['yaw']/3)/5+.65*abs(m['hz']-m['reference'])/.04+1e3*(1-m['stable'])
 check(r['cost'],c)
 vals[params(r)].append(c)
rank={k:.35*sum(v)+.30*max(v) for k,v in vals.items()}
assert tuple(load(lo/'frozen.json')['best'])==min(rank,key=rank.get)
print('asym rank',len(rank),min(rank.values()),flush=True)
bo=d/'有界自主'
values={(r['source'],r['history'],params(r)):float(r['score']) for r in tab(bo/'复筛.csv')}
root=(4.5,0.,.59,0.,1.,0.)
rank={}
for p in set(k[-1] for k in values)-{root}:
 ratios=np.array([[values[n,m,p]/values[n,m,root] for m in ['recent','reset']] for n in ['D1','CL2','CR1']])
 means=ratios.mean(1)
 rank[p]=(not (max(means)<=1 and min(means)<1),.60*ratios.max()+.40*means.mean())
assert min(rank,key=rank.get)==tuple(load(bo/'frozen.json')['winner']['v'])
print('bounded rank',len(rank),min(rank.values()),flush=True)
