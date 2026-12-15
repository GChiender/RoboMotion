"""Check rejections against configuration, the original gate and raw plant records."""
import sys
from pathlib import Path
from math import degrees,pi,remainder
from collections import Counter
import numpy as np
from .study import require,sha,load
from .decision import precheck
from .audit import save
from .dock import design
from s2r_watch.stage import Gate


def audit(root,out):
    cfg,_=design()
    require(load(root/'设计.json')==cfg,'configuration changed')
    rows=[]
    for (s,k,a),r in zip(cfg['jobs'],load(root/'回执.json'),strict=True):
        path=root/k/a
        require((s,k,a)==(r['site'],r['kind'],r['arm']) and r==load(path/(s+'-run.json')),'receipt')
        f,=path.rglob(s+'_sr9_flat_clean/trace.npz')
        require(sha(f)==r['record']['trace'] and sha(path/(s+'-body.npz'))==r['pose'],'trace')
        log=load(f.with_name('review.json'))
        require(not log['checks'] and not log['replies'] and not log['hit'],'invalid rejection')
        reason=log['reason']
        refusal=next(x for x in log['events'] if x['status']=='REVIEW')
        permits=[e['ms'] for e in log['events'] if e['permit']]
        t=refusal['ms']
        require((reason=='not_stopped' and t==0 and not permits) or
            (reason=='action_timeout' and t==30200 and permits and max(permits)<t),'time')
        history=load(path/(s+'-gate.json'))
        angle=cfg['initial'][s]
        reject=precheck(s,degrees(angle))
        require(reject['reason']=='HOME_HEADING' and not reject['started'] and not reject['device'],'preflight')
        gate=Gate(cfg['home'])
        with np.load(f) as z:
            ob=z['observations']
            require(not ob[:,17].any() and not z['command'].any() and not z['requested'].any(),'moved')
            require(len(history)==len(ob)+1 and history[-1]['t']==t+600 and np.isfinite(z['mit']).all() and z['mit'].shape[1:]==(16,6),'feedback')
            for i,item in enumerate(history):
                q=dict(item)
                stamp=q.pop('t')
                for field in ('arrival','phase','since','allowed'):q.pop(field)
                require(stamp==i*20 and abs(remainder(q['yaw'],2*pi))>pi/36 and
                    abs(remainder(q['yaw']-angle,2*pi))<pi/36,'bay')
                require(not item['allowed'] and not gate.sample(stamp,**q) and item['phase']==gate.phase,'replay')
        rows.append(dict(site=s,kind=k,heading_deg=degrees(angle),observed_deg=degrees(history[0]['yaw']),
            still=int(history[0]['still']),reason=reason,review_ms=t,graph_permits=len(permits),ticks=len(ob),checks=len(history),
            proposal=reject['reason'],executed=0,returned=0,device=0,trace=sha(f),gate=sha(path/(s+'-gate.json'))))
    require(len(rows)==80 and len({(r['site'],r['kind']) for r in rows})==80,'missing')
    out.mkdir()
    save(out,'未出发',rows)
    print('Verified',Counter(r['reason'] for r in rows),sum(r['ticks'] for r in rows))


if __name__=='__main__':audit(Path(sys.argv[1]),Path(sys.argv[2]))
