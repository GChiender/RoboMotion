"""Fixed physical intervals from the old 45-degree alarm. Pair the same timing, pose and noise."""
from pathlib import Path
import sys
import numpy as np
from s2r_dispatch.collate import csv_out,read
from .matrix import mount,optics,watch,load,require,sha,OLD

def run(root,src,out):
    require(sha(root/'SHA256SUMS')==OLD,'source')
    inputs=read(root/'路线审核/任务.csv')
    original=read(root/'成像对照.csv')
    maps=load(src/'全部地图.json')
    rows=[]
    for r in inputs:
        if r['deg']!='45' or not r['zero_start']:continue
        site=r['site']
        first,last=int(r['zero_start']),int(r['alarm_source'])
        p=root/'双向对照/45/normal'/r['source']
        with np.load(p/load(p/'result.json')['name']/'trace.npz') as z,np.load(p/'monitor.npz') as m:
            q=np.vstack([z['warm'],z['plant'][:,:13]])
            known={int(z[1]):(z[2:],d) for z,d in zip(m['stamps'],m['depth'],strict=True)}
        other={int(k['seed']):k for k in original if k['site']==site and k['source_deg']==k['angle_deg']=='45'}
        require(len(other)==33,'seed set')
        with mount.mount(45),optics.camera():
            gate=watch.GeometryGate(maps[site])
            for seed,old in sorted(other.items()):
                pair=[]
                for t in (first,last):
                    prior,d=known[t]
                    frame=watch.render(maps[site],t,q[(t+3180)//20,:7],seed=seed)
                    pair.append(watch.observe(t+100,gate,frame,prior)[-1])
                a,b=pair
                valid=all(k['xy_m'] is not None and k['conflict'] is False for k in pair)
                mm=pad=deg=None
                if valid:
                    mm=float(1000*np.linalg.norm(np.array(a['xy_m'])-b['xy_m']))
                    pad=1000*(a['position_pad_m']+b['position_pad_m'])
                    deg=abs(np.degrees(np.angle(np.exp(1j*(a['yaw_rad']-b['yaw_rad'])))))+a['yaw_pad_deg']+b['yaw_pad_deg']
                rows.append(dict(site=site,seed=seed,first=first,last=last,true_mm=r['true_mm'],true_deg=r['true_deg'],
                    old_upper_mm=old['upper_mm'],old_deg=old['upper_deg'],old_trip=int(old['verdict']!='inside'),
                    est_mm=mm,pad_mm=pad,upper_mm=mm+pad if valid else None,upper_deg=deg,
                    min_axis=min(min(k['x_support'],k['y_support']) for k in pair),
                    trip=int(not valid or mm+pad>50 or deg>5)))
    csv_out(out,rows)
    for r in rows[::33]:
        batch=[s for s in rows if r['site']==s['site'] and s['seed']!=871]
        print(r['site'],r['old_upper_mm'],r['upper_mm'],r['upper_deg'],sum(s['old_trip'] for s in batch),sum(s['trip'] for s in batch))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
