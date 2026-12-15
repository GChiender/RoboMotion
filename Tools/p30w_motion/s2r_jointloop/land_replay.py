"""Frozen historical receipt replay. Camera simulation, veto and scoring are separate stages."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

import numpy as np

from .land import CALIBRATION, GeometryGate, SLOPES, WIDTH, wrap
from .land_camera import render

SOURCE='视觉/持续停稳01'
HALL='原厂策略闭环/跨速接触01'
HOLD_SET=('primary','common_bias','stress')
CONDITIONS=('native','front','block','narrow','blackout','stale','misregister')
DEFAULT_SEED=41782


def need(check,reason):
    if not check: raise ValueError(reason)


def digest(file):
    h=sha256()
    with Path(file).open('rb') as f:
        for chunk in iter(lambda:f.read(1048576),b''):
            h.update(chunk)
    return h.hexdigest()


def read(file):
    return json.loads(file.read_text(encoding='utf8'))


def save(file,data):
    with file.open('x',encoding='utf8') as stream:
        json.dump(data,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def records(file):
    with file.open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def csv_write(file,rows):
    with file.open('x',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_at(plant,pack,t):
    """Only used by the image generator. Return exact prior, never reconstructed from truth."""
    need(t%20==0 and 0<t<=len(plant)*20,'time not in historical timeline')
    j=t//20
    if pack is not None:
        row=pack[159+j]
        need(row[0]==row[5]==t and np.isfinite(row[1:4]).all(),'unsynchronized prior')
        prior=row[1:4].copy()
    else:prior=None
    return plant[j-1,:7].copy(),prior


def mask(depth,case):
    """Simulated foreground and outages. Depth remains raw axial millimetres."""
    z=depth.copy()
    if case=='front':
        z[1]=0
    elif case=='narrow':
        z[:,np.abs(SLOPES)>math.tan(math.radians(12.))]=0
    elif case=='blackout':
        z.fill(0)
    elif case=='block':
        # Upright cylinder centered 0.85 m forward of front lens, radius 0.25 m.
        # First root of (x-.85)^2 + (s*x)^2 = .25^2.
        a=1.+SLOPES**2
        disc=.85**2-a*(.85**2-.25**2)
        visible=disc>=0.
        distance=(.85-np.sqrt(np.maximum(0.,disc)))/a
        z[0,visible]=np.minimum(z[0,visible],np.rint(1000.*distance[visible]).astype(np.uint16))
    elif case not in ('native','misregister','stale'):
        raise ValueError('unknown condition')
    return z


def decide(gate,now_ms,frame,prior,goal,old_accept,map_shift_m,has_estimate):
    """No access to true pose or scored errors. A veto can only remove an old receipt."""
    offset=np.array([map_shift_m,0.,0.])
    r=gate.check(now_ms,frame,prior-offset,goal-offset)
    if r['xy_m'] is not None:
        r['xy_m'][0]+=map_shift_m
    r['accepted']=bool(old_accept and r['allow'])
    r['discharge']=bool(old_accept and r['safe_to_continue']) if has_estimate else None
    if not has_estimate:
        for key in ('conflict','safe_to_continue','prior_delta_m','prior_delta_deg'):
            r[key]=None
    return r


def score(plant,goal):
    need(len(plant)>=25 and np.isfinite(plant[-25:,:13]).all(),'invalid 500 ms score span')
    w,x,y,z=plant[-1,3:7]
    yaw=math.atan2(2.*(w*z+x*y),w*w+x*x-y*y-z*z)
    pos=math.dist(plant[-1,:2],goal[:2])
    ang=abs(math.degrees(wrap(yaw-goal[2])))
    v=float(np.max(np.hypot(plant[-25:,7],plant[-25:,8])))
    g=float(np.max(np.abs(plant[-25:,12])))
    return dict(valid=bool(pos<=.08 and ang<=5. and v<=.01 and g<=.05),
                true_mm=1000.*pos,true_deg=ang,true_v_mm_s=v*1000.,true_w_rad_s=g)


def inputs(root):
    """Inventory restricted to sealed trajectories and maps selected before any scoring."""
    from s2r_rgb.unseen import unseen
    reference={}
    def checked(base,rel):
        key=str(Path(base)/rel)
        path=root/key
        need(path.resolve().is_relative_to((root/base).resolve()),'unsafe input path')
        value=digest(path)
        need(value==manifests[base].get(str(Path(rel))),'hash mismatch '+key)
        reference[key]=value
        return path
    manifests={}
    for base in (SOURCE,HALL):
        seal=root/base/'SHA256SUMS'
        manifests[base]={str(Path(path)):sha for sha,path in (row.split(maxsplit=1)
                            for row in seal.read_text(encoding='utf8').splitlines())}
        reference[str(Path(base)/'SHA256SUMS')]=digest(seal)
    receipts=records(checked(SOURCE,'guard/逐回执.csv'))
    archive={(r['trace'],int(r['index'])):r for r in receipts}
    rooms=read(checked(HALL,'新增巡检/design.json'))['layouts']
    scenes={s['id']:s for s in unseen()[2:]+rooms}
    assets=[]
    for r in records(checked(SOURCE,'guard/逐圈.csv')):
        if r['scenario'] not in HOLD_SET: continue
        rel=Path(r['trace'])
        a=checked(SOURCE,rel)
        b=checked(SOURCE,rel.with_suffix('.json'))
        need(reference[str(a.relative_to(root))]==r['npz_sha'] and
             reference[str(b.relative_to(root))]==r['json_sha'],'two conflicting seals')
        assets.append((r['scenario'],r['layout'],r['model'],r['terrain'],r['kd'],a,b))
    for key in ('sr9','wheel','contact'):
        for scene in rooms:
            name=scene['id']
            a=checked(HALL,'新增巡检/'+key+'/'+name+'.npz')
            b=checked(HALL,'新增巡检/'+key+'/'+name+'_events.json')
            assets.append(('goal_init',name,key,'flat','',a,b))
    need(len(assets)==68,'incomplete historical selection')
    return scenes,assets,archive,reference


def construct(root):
    scenes,assets,archive,reference=inputs(root)
    frames=[];expected=[];idx=[];meta=[]
    for seq,(group,sid,model,terrain,kd,raw,log) in enumerate(assets):
        with np.load(raw,allow_pickle=False) as records:
            plant=records['plant']
            pack=records['packet'] if group!='goal_init' else None
        doc=read(log)
        need(list(range(len(doc['feedback'])))==[f['index'] for f in doc['feedback']],'order')
        meta.append(dict(trial=seq,group=group,sid=sid,model=model,terrain=terrain,kd=kd,
            trace=str(raw.relative_to(root)),events=str(log.relative_to(root)),tasks=len(doc['tasks']),
            feedback=len(doc['feedback'])))
        for f in doc['feedback']:
            now=f['ms'];number=f['index']+1
            need(now%200==0 and now>200 and now<=len(plant)*20,'unaligned feedback')
            _,point,yaw,_=doc['tasks'][f['index']]
            goal=(*point,yaw)
            seqid=len(idx)
            idx.append(dict(event=seqid,trial=seq,group=group,sid=sid,model=model,terrain=terrain,kd=kd,
                           index=number,now_ms=now,old_accept=bool(f['accepted'])))
            for age in (100,200):
                stamp=now-age
                q,prior=read_at(plant,pack,stamp)
                frame=render(scenes[sid],stamp,q,seed=DEFAULT_SEED+seqid)
                frames.append((stamp,frame['depth_mm'],prior if prior is not None else goal,goal))
            result=score(plant[:now//20],goal)
            if pack is not None:
                old=archive[(str(raw.relative_to(root/SOURCE)),number)]
                need(int(old['ms'])==now and int(old['accepted'])==int(f['accepted']),'old mismatch')
                need(abs(float(old['true_mm'])-result['true_mm'])<1.e-6 and
                     abs(float(old['true_deg'])-result['true_deg'])<1.e-6,'wrong truth alignment')
                need((old['verdict'] in ('valid','false_reject'))==result['valid'],'wrong verdict')
            expected.append(dict(event=seqid,**result))
    need(Counter(d['group'] for d in idx)==Counter(primary=664,common_bias=36,stress=296,
                                                 goal_init=474),'incomplete events')
    return scenes,meta,idx,frames,expected,reference


def prepare(root,out):
    scenes,meta,idx,frames,expected,reference=construct(root)
    out.mkdir()
    save(out/'地图.json',scenes)
    save(out/'原件.json',reference)
    save(out/'回执提议.json',idx)
    save(out/'裁判.json',expected)
    csv_write(out/'逐圈来源.csv',meta)
    stamps,z,prior,goal=map(np.asarray,zip(*frames))
    np.savez_compressed(out/'观测.npz',stamp_ms=stamps,depth_mm=z,prior=prior,goal=goal)
    print('prepared',len(meta),len(idx),len(z),len(reference))


def on_frame(task):
    room,p,stamps,depths,priors,goals=task
    gate=GeometryGate(room)
    result=[]
    for condition in CONDITIONS:
        j=int(condition=='stale')
        z=mask(depths[j],condition)
        frame=dict(stamp_ms=int(stamps[j]),depth_mm=z,calibration=CALIBRATION)
        offset=.065 if condition=='misregister' else 0.
        out=decide(gate,p['now_ms'],frame,priors[j],goals[j],p['old_accept'],offset,
                   p['group']!='goal_init')
        result.append(dict(**p,condition=condition,frame_index=2*p['event']+j,
                      stamp_ms=frame['stamp_ms'],map_dx_m=offset,**out))
    return result


def replay(out,workers):
    # Deliberately use only observation files. No reference to raw trajectory or referee file.
    idx=read(out/'回执提议.json')
    scenes=read(out/'地图.json')
    with np.load(out/'观测.npz',allow_pickle=False) as a:
        stamps,depths,priors,goals=(a[k] for k in ('stamp_ms','depth_mm','prior','goal'))
    need(len(idx)*2==len(stamps)==len(depths)==len(goals)==len(priors),'bad input')
    jobs=[]
    for i,entry in enumerate(idx):
        need(entry['event']==i and set(entry)=={'event','trial','group','sid','model','terrain','kd',
                                             'index','now_ms','old_accept'},'bad proposal')
        pair=slice(i*2,i*2+2)
        jobs.append((scenes[entry['sid']],entry,stamps[pair],depths[pair],priors[pair],goals[pair]))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [x for batch in pool.map(on_frame,jobs,chunksize=10) for x in batch]


if __name__=='__main__':
    mode=sys.argv[1]
    out=Path(sys.argv[2])
    if mode=='prepare':prepare(Path(sys.argv[3]),out)
    elif mode=='replay':
        rows=replay(out,int(sys.argv[3]))
        save(out/'几何决策.json',rows)
        print('decisions',len(rows))
    else: raise ValueError('unknown action')
