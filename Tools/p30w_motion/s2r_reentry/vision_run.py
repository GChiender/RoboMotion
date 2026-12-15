"""Replay held simulation poses using only current measured depth for warning votes."""
from concurrent.futures import ProcessPoolExecutor
import json,os,sys
from pathlib import Path

import numpy as np
from s2r_crossing.vision_scene import layout,PINS
from s2r_crossing.vision_run import save
from s2r_clearview.camera_scene import sha,need,sources,HERE,mj,TASK,DESIGN,MODEL,index,arrival
from s2r_clearview.depth_run import terrain
from s2r_clearview.low_follow import Follow
from .vision import Wide,CENTER,position
from . import sensor
from .vision_score import path_plan,pose_truth,evaluate,CLOCK,SITES,MODES

SLICES=(slice(None),CENTER,slice(70,186),slice(104,152))


def plant_data(r):
    f=HERE/r['source']
    need(f==f.resolve() and f.is_relative_to(HERE/'三维') and sha(f)==r['trace'],'trace')
    with np.load(f) as z:
        x=z['plant'][:1000]
        order=z['axis']
    need(x.shape==(1000,45) and np.isfinite(x).all(),'pose')
    return x,order


def clip(p,plant,order,c,path):
    need(tuple(int(p.m.joint(n).qposadr[0]) for n in order)==p.order,'joint order')
    near=Follow(p.reference[:,CENTER],p.view,p.grade)
    emergency=Follow(p.reference[:,CENTER],p.view,p.grade)
    narrow=Follow(p.reference[:,CENTER],p.view,p.grade)
    out=[]
    for t in CLOCK:
        j=index(t)
        need((j+1)*20<=t<(j+2)*20,'pose not yet available')
        q=np.empty(23)
        q[:7]=plant[j,:7]
        q[list(p.order)]=plant[j,13:29]
        x=position(c['side'],t-c['reference'],path[0]=='extended') if c['target'] else None
        image=p.frame(p.view,q,x)
        narrow_frame=p.reference[:,CENTER].copy()
        narrow_frame[:,56:104]=image[:,104:152]
        a=p.sample(t,image)
        b=near.sample(t,image[:,CENTER])['follow20']
        hand=sensor.clip(image,p.reference)
        need(hand.shape==(96,160) and np.array_equal(hand[:,22:138],image[:,70:186]) and
             np.array_equal(hand[:,:22],p.reference[:,48:70]) and
             np.array_equal(hand[:,138:],p.reference[:,186:208]),'near width')
        branch=emergency.sample(t,hand)['follow20']
        d=narrow.sample(t,narrow_frame)['follow20']
        need(a['inner']==b['warning'] and a['inner_quality']==b['quality'],'center mismatch')
        # Labels below are measured after all three current-frame decisions.
        p.render.enable_segmentation_rendering()
        seg=p.render.render()
        p.render.disable_segmentation_rendering()
        target=(seg[:,:,0]==p.target)&(seg[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))
        counts=[int(target[:,s].sum()) for s in SLICES]
        need(counts[0]>=counts[1]>=counts[2]>=counts[3] and (x is not None or counts[0]==0),'visibility')
        out.append((t,arrival(t),x is not None,counts,a,b,branch,d))
    return out


def calibration(p):
    """Known floor cells around the crossing. Do not insert an artificial target frame."""
    v=p.reference[45:51,125:131]
    a=np.deg2rad(p.view)
    shift=(np.arange(6)[:,None]-2.5)/32
    f=shift*np.cos(a)-(6.-v)*np.sin(a)
    z=shift*np.sin(a)+(6.-v)*np.cos(a)
    err=float(np.max(abs(z+p.grade[0]*f+p.grade[1]*shift.T)))
    need(err<.001 and v.shape==(6,6),'DW floor')
    return err


def one(items):
    out=[];events=[]
    for r,c in items:
        site=r['site']
        scene,center,forward,axis=layout(site)
        if c['target']:
            x,y,h=c['anchor']
            np.testing.assert_allclose([x,y],scene['start'],atol=1e-12)
            np.testing.assert_allclose([np.cos(h),np.sin(h)],forward[:2],atol=1e-12)
        plant,order=plant_data(r)
        pose=pose_truth(r,c,plant)
        header=terrain(r)
        for route in path_plan(scene,center,axis,c):
            for angle in (0,50):
                for h in ([.55,1.70] if c['target'] else [.55]):
                    p=Wide(site,scene,angle,h,forward[:2])
                    try:
                        err=calibration(p)
                        frames=clip(p,plant,order,c,route)
                        meta=dict(trace=r['trace'],pose=r['pose'],terrain_sha=header,geometry=p.digest,
                             image=p.rgb.hexdigest(),depth_sha=p.input.hexdigest(),floor_error_m=err)
                        a,b=evaluate(r,c,route,angle,h,pose,frames,meta)
                        out.extend(a);events.extend(b)
                    finally:p.render.close()
    return out,events


def summarize(rows):
    groups=[]
    for route in ('empty','old','wall','extended'):
        for target in (['empty'] if route=='empty' else ['short','tall']):
            for deg in (0,50):
                for det in MODES:
                    z=[r for r in rows if (r['route'],r['target'],r['deg'],r['detector'])==(route,target,deg,det)]
                    need(len(z)==4,'group')
                    g=dict(route=route,target=target,deg=deg,detector=det,n=len(z),
                           unknown_runs=sum(bool(v['n_unknown']) for v in z),
                           alarm_runs=sum(bool(v['n_alarm']) for v in z),
                           handoff_gaps=sum(bool(v['first_to_end_gap_ms']) for v in z))
                    for k in ('frames','present','hidden','exposed_px','n_unknown','n_alarm','off_frames',
                              'false_events','miss','pre500','valid500','continuous','reverse_miss',
                              'reverse_pre500','reverse_continuous'):
                        if z[0][k] is not None:g[k]=sum(v[k] for v in z)
                    for k in ('lead_ms','reverse_lead_ms','wide_gain_ms','alarm_delay_ms'):
                        x=[v[k] for v in z if v[k] is not None]
                        if x:g[k]=[min(x),max(x)]
                    groups.append(g)
    return groups


def main(dest):
    need(not dest.exists() and os.environ.get('MUJOCO_GL')=='egl','EGL or target')
    cases=[t for t in sources() if t[0][0]['site'] in SITES]
    need([t[0][0]['site'] for t in cases]==list(SITES),'maps')
    out=[];events=[]
    with ProcessPoolExecutor(2) as pool:
        for a,b in pool.map(one,cases):
            out.extend(a);events.extend(b)
            print(a[0]['site'],len(out),len(events),flush=True)
    need(len(out)==224 and len({r['trace'] for r in out})==12,'scope')
    summary=summarize(out)
    dest.mkdir()
    save(dest,'观测',out);save(dest,'时段',events)
    meta=dict(inputs=dict(tasks=TASK,design=DESIGN,urdf=MODEL,maps=PINS,near=sha(Path(sensor.__file__))),sites=SITES,
        rows=len(out),segments=len(events),runs=12,clips=56,images=56*400,detectors=MODES,
        clock=dict(first_ms=CLOCK[0],period_ms=50,controller_ms=20,transfer_ms=80),
        widths_m=[8,5,3.625,1.5],groups=summary,render='EGL',version=mj.__version__,device=False,training=False,
        hashes={p.name:sha(p) for p in sorted(dest.glob('*.csv'))})
    with (dest/'统计.json').open('x',encoding='utf-8') as f:
        json.dump(meta,f,indent=2,ensure_ascii=False)
        f.write('\n')

if __name__=='__main__':main(Path(sys.argv[1]))
