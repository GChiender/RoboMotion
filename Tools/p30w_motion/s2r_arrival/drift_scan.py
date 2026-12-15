"""Measure drift during already recorded clipped stops. Read-only, no optimization."""
from pathlib import Path
import csv,sys,json
import numpy as np
from s2r_mission.branch import csv_out,read,m

def scan(j):
    for file in [j/'迁移核验/迁移.csv',j/'联合/接近对照.csv']:
        for r in read(file):
            if r['version']!='screen':continue
            f=j/r['source'] if 'source' in r else j/'policy'/r['path']
            if r['trace']!=m.sha(f):raise ValueError('hash')
            with np.load(f) as z:
                ob=z['observations'];zero=(abs(z['command']).max(axis=1)<=1.e-10)
            with np.load(f.parent.parent/'monitor.npz') as a:cap=a['anchors'][80:,1].astype(bool)
            if len(ob)!=len(cap) or not np.all(zero[cap]):raise ValueError('clock')
            stops=np.flatnonzero(np.diff(np.r_[0,cap,0])).reshape(-1,2)
            for i,k in stops:
                e=np.rad2deg(np.unwrap(ob[i:k,4])-ob[i,4]);l=np.argmax(abs(e))
                yield dict(site=r['site'],model=r.get('model','sr9'),file=str(f.relative_to(j)),start=int(i*20),
                          step=int(ob[i,1]+1),end=int(k*20),peak_ms=int((i+l)*20),peak_deg=abs(e[l]),signed_deg=e[l],
                          first_ms=next((int((i+b)*20) for b in np.flatnonzero(abs(e)>3.5)),None))

if __name__=='__main__':
    rows=list(scan(Path(sys.argv[1])))
    csv_out(Path(sys.argv[2]),rows)
    for th in (2.5,3.,3.5,4.):
        subset=[r for r in rows if r['peak_deg']>th]
        print(th,len(subset),[(r['site'],r['model'],round(r['peak_deg'],3)) for r in subset[:20]])
