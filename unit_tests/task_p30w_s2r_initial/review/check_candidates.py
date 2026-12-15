import csv,json,sys,numpy as np
from collections import defaultdict
from pathlib import Path
d=Path(sys.argv[1])
def tab(p):return list(csv.DictReader(p.open(encoding='utf-8-sig')))
def calc(f):
 rows=defaultdict(list)
 for r in tab(d/'开发'/f):
  n=r['segment'];n='D1' if n.startswith('D1') else n
  assert n in ['D1','CL2','CR1']
  k=(r['velocity'],float(r['dz']),float(r['damping']))
  err=sum(float(r[x])/scale for x,scale in [('leg',.03),('wheel',.60),('gyro',.15),('tilt',.8),('yaw',2)])/5
  if int(r['stable'])==0:err=1e4
  np.testing.assert_allclose(err,float(r['cost']))
  rows[n,k].append(err)
 return {(n,k):np.mean(z) for (n,k),z in rows.items()}
fast=calc('fast.csv');slow=calc('slow.csv')
base=('zero',0.,1.)
group={base}|{k for n,k in sorted(fast,key=fast.get)[:8]}
assert {k for n,k in slow}==group
cost={**fast,**slow}
rank={k:sum(w*cost[n,k]/cost[n,base] for w,n in [(.7,'D1'),(.15,'CL2'),(.15,'CR1')]) for k in group}
winner=json.loads((d/'开发/freeze.json').read_text())['winner']
assert tuple(winner['spec'])==min(rank,key=rank.get)
np.testing.assert_allclose(winner['score'],min(rank.values()))
print(len(fast),len(slow),min(rank.values()))
truth={(r['event'],r['turns'],r['i']):r for r in tab(d/'双向复验/视点.csv')}
for directory,fn in [('双向复验','视觉核验.csv'),('有界自主','双摄.csv')]:
 folder=d/directory
 files=tab(folder/'复验.csv') if directory=='有界自主' else json.loads((folder/'文件.json').read_text())
 cache={}
 for f in files:
  if not f['source'].startswith('D') or f['tag']=='prefix':continue
  z=np.load(folder/f['file']); t=z['board'];q=z['sim'][:,3:7];w,x,y,b=(q/np.linalg.norm(q,axis=1)[:,None]).T
  heading=np.degrees(np.unwrap(np.arctan2(2*(w*b+x*y),1-2*(y*y+b*b))))
  cache[f['source'],f['tag'],f.get('history',f.get('model'))]=t,heading
 rows=tab(folder/fn)
 for r in rows:
  t,h=cache[r['source'],r['tag'],r.get('history',r.get('model'))]
  ref=truth[r['event'],r['turns'],r['i']]
  stamps=np.array([int(ref[k]) for k in ['start_ns','return_ns']])
  assert t[0]<=stamps[0]<stamps[1]<=t[-1]
  diff=np.diff(np.interp(stamps-t[0],t-t[0],h))[0]-float(ref['degree'])
  np.testing.assert_allclose(float(r.get('error',r.get('delta'))),diff,atol=1e-8,rtol=0)
 print(directory,len(rows),'recomputed')
