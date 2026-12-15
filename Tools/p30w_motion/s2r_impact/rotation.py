"""Offline planar counterfactual only. No hybrid pose is used in MuJoCo."""
import sys,json
from pathlib import Path
import numpy as np
from s2r_mission.branch import read,csv_out
from s2r_rgb.inputs import sha,require
from . import spacing

def split(base,moved,turned,final):
    if not np.isfinite([base,moved,turned,final]).all():raise ValueError('non-finite gap')
    return ((moved-base)+(final-turned))/2,((turned-base)+(final-moved))/2

def analyze(root):
    cfg=json.loads((root/'近距/设计.json').read_text())
    inputs=read(root/'预警/分支.csv')
    out=[]
    for s in sorted(cfg['distances']):
        c=cfg['scenario'][s]|cfg['entries'][s]|dict(distance=cfg['distances'][s])
        for arm in ('prior','sector'):
            original=[r for r in inputs if r['site']==s and r['arm']==arm and r['reference']=='0']
            require([int(r['lead_ms']) for r in original]==list(range(0,641,80)),'time')
            poses=[]
            for r in original:
                p=root/'预警'/r['file']
                require(sha(p)==r['sha'],'source')
                with np.load(p) as f:poses.append(f['pose'])
            def metric(first,second):
                q=np.column_stack([first[:,:3],second[:,3:]])
                return float(spacing.inspect(c,q)[3].min()*1000)
            for n,(a,b) in enumerate(zip(poses,poses[1:])):
                ini,xy,heading,end=metric(a,a),metric(b,a),metric(a,b),metric(b,b)
                move,turn=split(ini,xy,heading,end)
                require(max(abs(ini-float(original[n]['gap_mm'])),abs(end-float(original[n+1]['gap_mm'])),
                  abs(move+turn-(end-ini)))<1e-8,'decomposition')
                out.append(dict(site=s,arm=arm,from_ms=n*80,to_ms=(n+1)*80,start_mm=ini,end_mm=end,
                    xy_only_mm=xy,yaw_only_mm=heading,xy_effect_mm=move,yaw_effect_mm=turn,
                    change_mm=end-ini,worse=int(ini>end),sign_loss=int(ini>0>=end)))
    return out

if __name__=='__main__':
    dest=Path(sys.argv[2])
    require(not dest.exists(),'new output')
    rows=analyze(Path(sys.argv[1]))
    csv_out(dest,rows)
    print('pairs',len(rows),'worse',sum(r['worse'] for r in rows),'reversed',sum(r['sign_loss'] for r in rows))
