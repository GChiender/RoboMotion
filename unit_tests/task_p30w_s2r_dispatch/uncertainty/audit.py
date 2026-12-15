"""Reconstruct every acknowledgement from raw MuJoCo states, independently of the analysis code."""
from pathlib import Path
import sys,csv,json,hashlib
import numpy as np

d=Path(sys.argv[1])
def table(p):
    with (d/p).open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def key(r):return (r['site'],r['model'],int(r['index']))
raw={key(r):r for r in table('动作逐项.csv') if r['variant']=='logged'}
rng={key(r):r for r in table('测距逐项.csv') if r['variant']=='reference'}
assert raw.keys()==rng.keys() and len(raw)==2696
seen=set();miss=[];extra=[]
for r in table('../整场复核01/路径/逐圈.csv'):
    p=d.parent/r['trace']; f=p.with_name('review.json')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==r['trace_sha'] and hashlib.sha256(f.read_bytes()).hexdigest()==r['review_sha']
    with np.load(p) as z:plant=z['plant']
    info=json.loads(f.read_text())
    for i,(t,re) in enumerate(zip(info['tasks'],info['replies'],strict=True)):
        k=(r['id'],r['model'],i)
        a=raw[k]; n=re['ms']//20
        assert re['ms']==int(a['ms'])==int(rng[k]['ms'])==20*n and k not in seen
        q=plant[n-26:n,:13]
        assert len(q)==26
        w,x,y,z=q[:,3:7].T
        angle=np.angle(np.exp(1j*(np.arctan2(2*(w*z+y*x),1-2*(y*y+z*z))-t[2])),deg=True)
        dist=np.linalg.norm(q[:,:2]-t[1],axis=1)
        v=np.linalg.norm(q[:,7:9],axis=1)
        m=[max(dist)*1000,max(abs(angle)),max(v)*1000,max(abs(q[:,12])),max(np.linalg.norm(q[:,10:13],axis=1))]
        valid=int(all(x<=y for x,y in zip(m,[80,5,10,.05])))
        assert valid==int(a['truth'])==int(rng[k]['truth'])
        assert np.allclose(m[:4],[float(a[j]) for j in ['truth_mm','truth_deg','speed_mm_s','spin']],atol=1e-8,rtol=0)
        if not valid:miss.append((k,re['ms'],m))
        if m[-1]>.05:extra.append((k,re['ms'],m[-1]))
        seen.add(k)
assert len(seen)==2696 and len(miss)==1 and len(extra)==3
print('reconstructed',len(seen),'primary fails',miss,'3D angular additional',extra)
