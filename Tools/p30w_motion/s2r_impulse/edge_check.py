"""Descriptive inspection of archived K610 views. Does not rescore or change any route."""
import csv
from hashlib import sha256
import json
import numpy as np
from s2r_scenecam.edge_eval import diagnose,controls
from .context import HERE,REGISTER
from .patrol import sha,require


def compare():
    registry=HERE/'巡检/工单.csv'
    require(sha(registry)==REGISTER[registry.name],'changed orders')
    with registry.open(encoding='utf-8-sig') as f:
        order,=[r for r in csv.DictReader(f) if r['site']=='K610']
    clocks=[129300,129800,129900]
    baseline=None
    pairs=[]
    for name,lag,field in [('waitstation',0,'base_trace'),('impulse',4,'trace'),('driveclock',5.5,'pressure_trace')]:
        root=HERE.parents[1]/('task_p30w_s2r_'+name)/'main/试验/ok/K610'
        with (root/'核验/单穿.csv').open(encoding='utf-8-sig') as f:
            receipt,=csv.DictReader(f)
        bundle,=root.rglob('K610-rgb.npz')
        trace=root/receipt['source']
        require(sha(trace)==order[field]==receipt['trace'] and sha(bundle)==receipt['rgb'],'trace mismatch')
        with np.load(bundle,allow_pickle=False) as data:
            clock,frames=data['clock'],data['rgb']
        with np.load(trace,allow_pickle=False) as data:
            command,plant=data['command'],data['plant']
        require(len(clock)==len(frames)==int(receipt['exact_frames']),'frame register')
        sample=plant[np.array(clocks)//20-1,3:7]
        if baseline is None:baseline=command,sample
        ref,q=baseline
        stop=min(len(command),len(ref))
        first=np.flatnonzero((ref[:stop]!=command[:stop]).any(axis=1))
        diff=abs(np.sum(q*sample,axis=1))/(np.linalg.norm(q,axis=1)*np.linalg.norm(sample,axis=1))
        angles=np.rad2deg(2*np.arccos(np.clip(diff,0,1)))
        events=[]
        unknown=[]
        for i,((ms,cam,raw,vote),img) in enumerate(zip(clock,frames,strict=True)):
            test=diagnose(img)
            require((test['raw'],test['vote'])==(raw,vote),'unexpected historical classifier')
            if vote==2:unknown.append(i)
            if not cam and ms in clocks:
                events.append(dict(index=i,ms=int(ms),camera=int(cam),angle_diff_deg=round(float(angles[clocks.index(ms)]),3),
                                   sha256=sha256(img.tobytes()).hexdigest(),**test))
        require(unknown==([2586,2596,2598] if not lag else []) and len(unknown)==int(receipt['unknown']),'review count')
        require([e['ms'] for e in events]==clocks,'missing front camera')
        pairs.append(dict(lag_ms=lag,rgb=receipt['rgb'],trace=receipt['trace'],checked=len(frames),unknown=unknown,
             first_command_change_ms=int(first[0]*20) if len(first) else None,events=events))
    require(len({e['sha256'] for run in pairs for e in run['events']})==9,'images unexpectedly equal')
    examples=controls()
    require([x['case'] for x in examples if x['vote']==2 and x['offline']==0]==['symmetric','pattern_cover'],'negative controls')
    return dict(site='K610',simulation=True,independent=False,policy_change=False,decision='REVIEW',cases=pairs,controls=examples)


if __name__=='__main__':
    print(json.dumps(compare(),ensure_ascii=False,indent=2))
