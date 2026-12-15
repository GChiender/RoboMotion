"""Replay the real DW plane in the old historical camera study. Offline observations only."""
import json,os,sys,csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from s2r_crossing.vision_run import save
from s2r_crossing.vision_scene import PINS
from .camera_scene import sources,need,sha,HERE,DESIGN,TASK,MODEL,mj
from .camera_score import score
from .depth_scene import DepthProjection,TILT
from .depth import MIN_HEIGHT,DIST,WIDTH

OLD=HERE.parents[1]/'task_p30w_s2r_clearview/camera/正式/观测.csv'
PIN='c118b6a092a2f8d853c1a2b4a86f994773e92fdd7f4318c8ec8d7371420fdabc'
def terrain(row):
    f=(HERE/row['source']).parents[1]/'result.json'
    info=json.loads(f.read_text())
    m=info['meta']
    need(info['site']==row['site'] and info['surface']==m['surface']=='DW' and
         m['origin']==[16.4,0.,0.] and m['angle']==-2.25 and m['strip'],'DW')
    np.testing.assert_allclose(m['normal'],[np.sin(TILT),0,np.cos(TILT)],atol=1e-12)
    return sha(f)

def evaluate(p,r,c,deg,h):
    frames,rgb,depth=p.run(r,c,deg,h)
    # Pass the two RGB columns through the historical scorer unchanged.
    rows,events=score(r,c,deg,c['target'],frames,rgb,p.digest)
    pair=[(*x[:6],x[-3],x[-1]) for x in frames]
    d,e=score(r,c,deg,c['target'],pair,rgb,p.digest)
    need(d[1]==rows[1],'scoring mismatch')
    target=('twin' if h==1.7 else 'short') if c['target'] else 'empty'
    for f in [d[0],*e]:
        if f['detector']=='original':f['detector']='depth'
    rows.append(d[0])
    events.extend(f for f in e if f['detector']=='depth')
    for f in rows+events:f['target']=target
    header=terrain(r)
    for f in rows:
        f.update(height_m=h if c['target'] else None,depth_sha=depth,terrain_sha=header,
                 center_z_m=float(p.center[2]))
    return rows,events

def one(items):
    site=items[0][0]['site']
    p=DepthProjection(site)
    rows=[];events=[]
    try:
        cal=[dict(site=site,**p.calibrate(deg,h)) for deg in [0,50] for h in [1.7,.55]]
        for r,c in items:
            for deg in [0,50]:
                for h in ([1.7,.55] if c['target'] else [1.7]):
                    a,b=evaluate(p,r,c,deg,h)
                    rows.extend(a);events.extend(b)
    finally:p.render.close()
    return rows,events,cal

def summarize(rows):
    groups=[]
    for deg in (0,50):
        for target in ['empty','twin','short']:
            for det in ['depth','original','paint']:
                z=[r for r in rows if (r['deg'],r['target'],r['detector'])==(deg,target,det)]
                need(len(z)==(32 if target=='empty' else 64),'matrix')
                g=dict(deg=deg,target=target,detector=det,n=len(z),
                       alarm_runs=sum(bool(r['n_alarm']) for r in z),
                       unknown_runs=sum(bool(r['n_unknown']) for r in z),
                       covered_runs=sum(bool(r['partial']+r['hidden']) for r in z))
                for k in ('frames','present','partial','hidden','lost_px','target_px','n_unknown','n_alarm',
                        'false_events','false_ms','actual500','fixed500','miss','pre500','valid500','reverse_miss','reverse_pre500'):
                    if z[0][k] is not None:g[k]=sum(r[k] for r in z)
                groups.append(g)
    return groups

def compare(rows):
    with OLD.open(encoding='utf-8-sig') as f:
        prev={(v['site'],v['kind'],int(v['deg'])):v for v in csv.DictReader(f) if v['detector']=='paint' and v['target']!='red'}
    need(len(prev)==192,'reference')
    for r in rows:
        old=prev[r['site'],r['kind'],r['deg']]
        for k in ('trace','first_capture','last_capture','geometry','entry_ms','deadline_ms'):
            need(old[k]==('' if r[k] is None else str(r[k])),k)

def main(dest):
    need(not dest.exists() and os.environ.get('MUJOCO_GL')=='egl' and sha(OLD)==PIN,'sources and EGL')
    rows=[];events=[];cal=[]
    with ProcessPoolExecutor(3) as pool:
        for a,b,c in pool.map(one,sources()):
            rows.extend(a);events.extend(b);cal.extend(c)
            print(a[0]['site'],len(rows),len(events),flush=True)
    compare(rows)
    need(len(rows)==960 and len({r['trace'] for r in rows})==96 and len(cal)==128,'scope')
    dest.mkdir()
    save(dest,'观测',rows);save(dest,'时段',events)
    meta=dict(inputs=dict(tasks=TASK,design=DESIGN,urdf=MODEL,maps=PINS,plane_reference=PIN),
         rows=len(rows),runs=96,clips=len(rows)//3,images=128000,segments=len(events),
         period_ms=50,transfer_ms=80,controller_ms=20,
         floor=dict(surface='DW',angle=-2.25,origin=[16.4,0,0]),threshold_m=MIN_HEIGHT,
         closer_m=DIST,halfwidth_m=WIDTH,calibration=cal,groups=summarize(rows),
         render='EGL',version=mj.__version__,device=False,training=False,
         hashes={p.name:sha(p) for p in sorted(dest.glob('*.csv'))})
    with (dest/'统计.json').open('x',encoding='utf-8') as f:
        json.dump(meta,f,indent=2,ensure_ascii=False)
        f.write('\n')

if __name__=='__main__': main(Path(sys.argv[1]))
