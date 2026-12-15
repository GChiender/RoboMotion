"""Historic slope replay, no feedback. Recompute current measurements before comparing labels."""
import csv
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import sys

from s2r_crossing.vision_run import save
from .camera_scene import HERE,sources,samples,arrival,need,sha,mj
from .camera_score import intervals,timing
from .depth_scene import DepthProjection
from .depth_run import terrain
from .low import BORDER
from .low_follow import Follow,METHODS as NAMES,REACQUIRE_MS

BASE=HERE.parents[1]/'task_p30w_s2r_clearview/depth/正式/观测.csv'
PIN='3d6a6c9e13d618c605f715c21802f49c6d6e48525e1545ec10eac92967c86486'

def replay(p,r,c,deg,h):
    p.rgb=sha256();p.input=sha256()
    ref=p.snapshot(deg,None,None,h,True)
    det=Follow(ref,deg,p.grade)
    records=[]
    for t,q,x in samples(r,c,p.m,p.order):
        depth=p.snapshot(deg,q,x,h)
        result=det.sample(t,depth)
        records.append((t,arrival(t),x is not None,*[result[n] for n in NAMES]))
    return records,p.rgb.hexdigest(),p.input.hexdigest()

def overlap(seq,start,end):
    need(seq[0]['begin_ms']<=start<end<=seq[-1]['end_ms'],'incomplete coverage')
    return sum(max(0,min(z['end_ms'],end)-max(z['begin_ms'],start))
               for z in seq if z['state']=='alarm')

def score(r,c,deg,h,raw):
    frames,image,depth=raw
    target=('twin' if h==1.7 else 'short') if c['target'] else 'empty'
    header=terrain(r)
    ref=c['reference']
    entry=float(r['entry_ms']) if r['entry_ms'] else None
    live=c['target']
    need(live==bool(entry) and sum(f[2] for f in frames)==91*live,'wrong trajectory')
    deadline=min(ref,entry) if live else None
    out=[]
    for i,name in enumerate(NAMES):
        idx=i-len(NAMES)
        seq=intervals(frames,idx)
        def count(state):return sum(z['frames'] for z in seq if z['state']==state)
        row=dict(site=r['site'],kind=r['kind'],deg=deg,target=target,detector=name,trace=r['trace'],
             terrain_sha=header,image=image,depth_sha=depth,frames=len(frames),
             first_capture=frames[0][0],last_capture=frames[-1][0],segments=len(seq),
             n_unknown=count('uncertain'),n_alarm=count('alarm'),
             first_alarm_ms=next((z['begin_ms'] for z in seq if z['state']=='alarm'),None),
             off_frames=sum(f[idx]['warning'] for f in frames if not f[2]),
             false_events=sum(z['state']=='alarm' for z in seq) if not live else None,
             false_ms=sum(z['end_ms']-z['begin_ms'] for z in seq if z['state']=='alarm') if not live else None,
             onset_ms=ref-1648 if live else None,reference_ms=ref if live else None,
             entry_ms=entry,deadline_ms=deadline)
        for prefix,start,end,limit in [('',ref-1648,ref+1440,deadline),('reverse_',ref+2540,ref+3980,ref+2540)]:
            info=timing(seq,start,end,limit if live else ref)
            row.update({prefix+k:v if live else None for k,v in info.items()})
        first=row['warning_ms']
        row['fixed500']=int(first is not None and ref-first>=500) if live else None
        row['actual500']=int(first is not None and entry-first>=500) if live else None
        # Any break of the *raw received warning* is a gap. No inferred retention.
        for name2,start,end in [('fixed',ref-500,ref+1440),('reverse',ref+2040,ref+3980),
                              ('strict',deadline-500 if live else ref-500,ref+1440)]:
            gap=end-start-overlap(seq,start,end) if live else None
            row[name2+'_uncovered_ms']=gap
            row[name2+'_continuous']=int(gap==0) if live else None
        out.append(row)
    return out

def one(items):
    p=DepthProjection(items[0][0]['site'])
    out=[]
    try:
        for r,c in items:
            for deg in (0,50):
                for h in ([1.7,.55] if c['target'] else [1.7]):
                    out.extend(score(r,c,deg,h,replay(p,r,c,deg,h)))
    finally:p.render.close()
    return out

def compare(rows):
    def key(v):return (v['site'],v['kind'],int(v['deg']),v['target'])
    with BASE.open(encoding='utf-8-sig') as f:
        old={key(z):z for z in csv.DictReader(f) if z['detector']=='depth'}
    need(len(old)==320 and len(rows)==1600 and len({(key(r),r['detector']) for r in rows})==1600,'matrix')
    for v in rows:
        a=old[key(v)]
        for k in ('trace','terrain_sha','image','depth_sha','first_capture','last_capture','entry_ms','deadline_ms'):
            need(a[k]==('' if v[k] is None else str(v[k])),'wrong input '+k)
        if v['detector']=='high95':
            for k in v.keys()&a.keys()-{'detector'}:
                need(a[k]==('' if v[k] is None else str(v[k])),'baseline '+k)

def summarize(rows):
    groups=[]
    for deg in (0,50):
        for target in ('empty','twin','short'):
            for det in NAMES:
                z=[r for r in rows if (r['deg'],r['target'],r['detector'])==(deg,target,det)]
                need(len(z)==(32 if target=='empty' else 64),'group')
                g=dict(deg=deg,target=target,detector=det,n=len(z),
                       alarm_runs=sum(bool(r['n_alarm']) for r in z),
                       unknown_runs=sum(bool(r['n_unknown']) for r in z),
                       off_runs=sum(bool(r['off_frames']) for r in z))
                for k in ('frames','n_unknown','n_alarm','off_frames','false_events','false_ms','actual500',
                          'fixed500','miss','pre500','valid500','reverse_miss','reverse_pre500',
                          'fixed_continuous','strict_continuous','reverse_continuous'):
                    if z[0][k] is not None:g[k]=sum(r[k] for r in z)
                groups.append(g)
    return groups

def main(dest):
    need(not dest.exists() and os.environ.get('MUJOCO_GL')=='egl' and sha(BASE)==PIN,'source or renderer')
    rows=[]
    with ProcessPoolExecutor(3) as pool:
        for group in pool.map(one,sources()):
            rows.extend(group)
            print(group[0]['site'],len(rows),flush=True)
    compare(rows)
    dest.mkdir()
    save(dest,'观测',rows)
    meta=dict(inputs=dict(depth=PIN),rows=len(rows),clips=320,runs=96,images=128000,
              clock=dict(period_ms=50,controller_ms=20,transfer_ms=80),border_m=BORDER,reacquire_ms=REACQUIRE_MS,
              methods=NAMES,groups=summarize(rows),render='EGL',version=mj.__version__,
              device=False,training=False,hashes={'观测.csv':sha(dest/'观测.csv')})
    with (dest/'统计.json').open('x',encoding='utf-8') as f:
        json.dump(meta,f,ensure_ascii=False,indent=2)
        f.write('\n')

if __name__=='__main__':main(Path(sys.argv[1]))
