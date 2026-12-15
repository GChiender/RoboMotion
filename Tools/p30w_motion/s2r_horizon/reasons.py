"""For each displacement/rotation veto recompute the interval from the original synthetic depth."""
from pathlib import Path
import sys
import numpy as np
from s2r_mission.branch import m,require,read,csv_out
from .trials import TARGET
from s2r_settle.catalog import relative


def bounds(root):
    loc=root/TARGET
    maps=m.load(loc/'任务/地图.json')
    for r in read(loc/'核验/任务.csv'):
        if not r['reason'].startswith('drift_'):continue
        source=root/relative(r['path'])
        require(source.resolve().is_relative_to(root.resolve()) and m.sha(source)==r['trace'],'archive')
        monitor=source.parent.parent/'monitor.npz'
        require(m.sha(monitor)==m.load(monitor.with_suffix('.json'))['monitor'],'monitor')
        with np.load(monitor) as z:
            frames=z['depth']
            stamps=z['stamps']
        scene=maps[r['site']]
        k0=int(r['zero_start']);fault=int(r['drift_alarm'])
        readout=m.watch.Watch()
        data=[]
        with m.scenario('lens'):
            align=m.watch.GeometryGate(scene)
            for t in range(k0,fault+1,20):
                pair=None
                if t>k0 and not (t-k0)%100:
                    j,=np.flatnonzero(stamps[:,0]==t)
                    _,at,*prior=stamps[j]
                    frame=dict(calibration=m.optics.CAL,stamp_ms=int(at),depth_mm=frames[j])
                    pair=m.watch.observe(t,align,frame,prior)
                    data.append(pair[-1])
                outcome=readout.update(t,True,pair)
                require((t==fault)==bool(outcome),'first veto')
        require('drift_'+outcome==r['reason'],'reason')
        yield dict(site=r['site'],method=r['method'],model=r['model'],fault=outcome,monitor_start=k0,
            alarm_ms=fault,source_ms=fault-100,body_mm=float(r['true_mm']),estimated_mm=readout.distance*1000,
            first_pad_mm=data[0]['position_pad_m']*1000,last_pad_mm=data[-1]['position_pad_m']*1000,
            bound_mm=readout.upper*1000,bound_deg=readout.yaw,sha256=m.sha(monitor))


if __name__=='__main__':csv_out(Path(sys.argv[2]),list(bounds(Path(sys.argv[1]))))
