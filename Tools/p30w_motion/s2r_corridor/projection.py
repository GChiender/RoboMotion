"""Fixed physical history and asynchronous timestamps. Never let truth or a better view replace a decision."""
import sys
from pathlib import Path
from .score import mount,np,watch,load,require,csv_out
from s2r_dispatch.collate import read


def main(root,source,out):
    maps=load(source/'全部地图.json')
    tasks=read(root/'路线审核/任务.csv')
    trials=[]
    for r in tasks:
        if not r['zero_start']:continue
        first,last=int(r['zero_start']),int(r['alarm_source'])
        site=r['site']
        f=root/'双向对照'/r['deg']/'normal'/r['source']
        with np.load(f/load(f/'result.json')['name']/'trace.npz') as trace:
            body=np.vstack([trace['warm'],trace['plant'][:,:13]])
        with np.load(f/'monitor.npz') as z:
            frames={int(row[1]):(row[2:],frame) for row,frame in zip(z['stamps'],z['depth'],strict=True)}
        for deg in (0,45):
            with mount.mount(deg):
                gate=watch.GeometryGate(maps[site])
                for seed in range(871,904):
                    fits=[]
                    for at in (first,last):
                        prior,original=frames[at]
                        pose=body[(at+3180)//20,:7]
                        frame=watch.render(maps[site],at,pose,seed=seed)
                        if seed==871 and deg==int(r['deg']):
                            require(np.array_equal(frame['depth_mm'],original),'archived depth')
                        fits.append(watch.observe(at+100,gate,frame,prior)[2])
                    ok=all(f['xy_m'] is not None and f['conflict'] is False for f in fits)
                    dist=pad=turn=None
                    if ok:
                        a,b=fits
                        dist=float(np.linalg.norm(np.array(b['xy_m'])-a['xy_m'])*1000)
                        pad=(a['position_pad_m']+b['position_pad_m'])*1000
                        turn=abs(np.degrees(np.angle(np.exp(1j*(a['yaw_rad']-b['yaw_rad'])))))+a['yaw_pad_deg']+b['yaw_pad_deg']
                    verdict='invalid' if not ok else 'drift_displacement' if dist+pad>50 else 'drift_rotation' if turn>5 else 'inside'
                    if seed==871 and deg==int(r['deg']):require(verdict==r['reason'],'counterfactual')
                    trials.append(dict(site=site,source_deg=r['deg'],angle_deg=deg,seed=seed,
                           start=first,last=last,source_mm=r['true_mm'],source_turn=r['true_deg'],
                           observed_mm=dist,pad_mm=pad,upper_mm=(pad+dist) if ok else None,
                           upper_deg=turn,verdict=verdict))
    csv_out(out,trials)
    for r in trials:
        if r['seed']!=871:continue
        k=tuple(r[n] for n in ('site','source_deg','angle_deg'))
        extra=[t for t in trials if t['seed']!=871 and tuple(t[n] for n in ('site','source_deg','angle_deg'))==k]
        print(k,*(round(r[n],3) if r[n] is not None else '-' for n in ('observed_mm','pad_mm','upper_mm','upper_deg')),
           r['verdict'],sum(t['verdict']!='inside' for t in extra),sum(t['verdict']=='invalid' for t in extra))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
