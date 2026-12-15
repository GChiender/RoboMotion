"""Offline P30W self-occlusion study from approved historical simulation trajectories."""
import json,sys,os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from hashlib import sha256
from s2r_crossing.vision_run import save
from s2r_crossing.vision_scene import PINS
from .camera_scene import Projection,sources,TASK,DESIGN,MODEL,HERE,sha,mj,need
from .camera_score import score

def one(items):
    site=items[0][0]['site']
    p=Projection(site)
    rows=[];events=[]
    try:
        for r,c in items:
            need(site==r['site'],'site')
            for deg in (0,50):
                for tint in ([False,True] if c['target'] else [False]):
                    frames,digest=p.replay(r,c,deg,tint)
                    line,seq=score(r,c,deg,tint,frames,digest,p.digest)
                    rows.extend(line)
                    events.extend(seq)
    finally:p.render.close()
    return rows,events

def summarize(rows):
    groups=[]
    for v in (0,50):
        for target in ('empty','red','twin'):
            for det in ('original','paint'):
                z=[r for r in rows if (r['deg'],r['target'],r['detector'])==(v,target,det)]
                need(len(z)==(32 if target=='empty' else 64),'group')
                agg=dict(deg=v,target=target,detector=det,n=len(z),
                    unknown_runs=sum(bool(r['n_unknown']) for r in z),
                    alarm_runs=sum(bool(r['n_alarm']) for r in z),
                    covered_runs=sum(r['partial']+r['hidden']>0 for r in z))
                for k in ('frames','present','partial','hidden','lost_px','target_px','n_unknown','n_alarm',
                    'false_events','false_ms','actual500','fixed500','miss','pre500','valid500','reverse_miss','reverse_pre500'):
                    if z[0][k] is not None:agg[k]=sum(r[k] for r in z)
                groups.append(agg)
    return groups

def main(dest):
    need(os.environ.get('MUJOCO_GL')=='egl','require EGL')
    need(not dest.exists(),'new folder')
    rows=[];events=[]
    with ProcessPoolExecutor(3) as pool:
        for line,seq in pool.map(one,sources()):
            rows.extend(line);events.extend(seq)
            print(line[0]['site'],len(rows),len(events),flush=True)
    need(len(rows)==640 and len({r['trace'] for r in rows})==96,'scope')
    dest.mkdir()
    save(dest,'观测',rows);save(dest,'时段',events)
    meta=dict(inputs=dict(tasks=TASK,design=DESIGN,urdf=MODEL,maps=PINS),
        rows=len(rows),runs=96,clips=len(rows)//2,images=len(rows)//2*400,period_ms=50,
        transfer_ms=80,controller_ms=20,window='400 captures starting at 20-69 ms, previous 20 ms state held',
        segments=len(events),groups=summarize(rows),render='EGL',version=mj.__version__,device=False,training=False,
        hashes={p.name:sha(p) for p in sorted(dest.glob('*.csv'))})
    with (dest/'统计.json').open('x',encoding='utf-8') as f:
        json.dump(meta,f,indent=2,ensure_ascii=False)
        f.write('\n')
    return meta

if __name__=='__main__':main(Path(sys.argv[1]))
