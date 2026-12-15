"""Post-hoc held-state scoring and an independent MuJoCo static ray intersection oracle."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import math
import sys
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .land_camera import render
from .land import GeometryGate, CALIBRATION
from .land_replay import (
    HOLD_SET,CONDITIONS,need,read,records,save,csv_write,digest,construct,replay,decide,
)


class MjView:
    """Static twin of patrol30/body.install and s2r_recheck/grade.ramp. No policy or body mesh."""
    def __init__(self,scene,grade):
        spec=ET.Element('mujoco')
        body=ET.SubElement(spec,'worldbody')
        width,height=scene['size']
        p=0. if grade>=0 else width
        half=math.radians(grade)/2.
        ET.SubElement(body,'geom',type='plane',size='0 0 .1',pos=f'{p} 0 0',
                      quat=f'{math.cos(half)} 0 {-math.sin(half)} 0')
        walls=[(-.1,0,0,height,2.5),(width,0,width+.1,height,2.5),
               (0,-.1,width,0,2.5),(0,height,width,height+.1,2.5)]
        for x,y,r,t,z in walls+scene['boxes']:
            ET.SubElement(body,'geom',type='box',size=f'{(r-x)/2} {(t-y)/2} {z/2}',
                          pos=f'{(r+x)/2} {(t+y)/2} {z/2}')
        self.m=mj.MjModel.from_xml_string(ET.tostring(spec,encoding='unicode'))
        self.d=mj.MjData(self.m)
        mj.mj_forward(self.m,self.d)

    def sensor(self,q):
        rot=np.empty(9)
        mj.mju_quat2Mat(rot,np.ascontiguousarray(q[3:7]))
        tangent=rot.reshape(3,3)[:,0]
        normal=tangent.copy()
        normal[2]=0.
        normal/=np.linalg.norm(normal)
        lateral=np.cross([0.,0.,1.],normal)
        coord=np.linspace(-1.,1.,193)*math.tan(math.radians(55.))
        dirs=normal+coord[:,None]*lateral
        scale=np.linalg.norm(dirs,axis=1)
        dirs/=scale[:,None]
        ranges=np.empty((2,193))
        hit=np.empty(193,dtype=np.int32)
        for row,direction in enumerate((1.,-1.)):
            center=q[:3]+(.25*direction)*tangent
            mj.mj_multiRay(self.m,self.d,center,(dirs*direction).ravel(),None,1,-1,
                           hit,ranges[row],193,16.)
        depth=ranges/scale
        return np.where((depth>=.20)&(depth<=8.),np.rint(1000*depth),0).astype(np.uint16)


def count(batch,key):
    need(all(isinstance(d[key],bool) and isinstance(d['valid'],bool) for d in batch),
         'no partial denominators')
    total=len(batch)
    valid=sum(d['valid'] for d in batch)
    invalid=total-valid
    ok=sum(d[key] for d in batch)
    ca=sum(d[key] and d['valid'] for d in batch)
    fa=ok-ca
    fr=valid-ca
    return dict(total=total,valid=valid,invalid=invalid,accept=ok,reject=total-ok,
                correct_accept=ca,false_accept=fa,false_reject=fr,correct_reject=invalid-fa,
                fa_rate=fa/invalid if invalid else None,fr_rate=fr/valid if valid else None)


def scan_reference(source,out,maps,idx,results):
    meta=records(out/'逐圈来源.csv')
    oracle={}
    rays=frames=wrong=maxdiff=0
    offsets={}
    for trial in meta:
        sid=trial['sid']
        surface=trial['terrain']
        grade=0. if surface=='flat' else 2. if surface.startswith('up') else -2.
        if (sid,grade) not in oracle: oracle[sid,grade]=MjView(maps[sid],grade)
        view=oracle[sid,grade]
        with np.load(source/trial['trace'],allow_pickle=False) as f: plant=f['plant']
        for entry in idx:
            if entry['trial']!=int(trial['trial']):continue
            for age in (100,200):
                stamp=entry['now_ms']-age
                q=plant[stamp//20-1,:7]
                ideal=render(maps[sid],stamp,q,noise=False)['depth_mm']
                reference=view.sensor(q)
                delta=np.abs(ideal.astype(int)-reference)
                rays+=int(ideal.size)
                frames+=1
                wrong+=int(np.count_nonzero(delta))
                maxdiff=max(maxdiff,int(delta.max()))
            # This lookup is used only after the decision file is frozen.
            q=plant[entry['now_ms']//20-1,:7]
            w,x,y,z=q[3:]
            offsets[entry['event']]=(q[:2],math.atan2(2*(w*z+x*y),1.-2*(y*y+z*z)))
    for row in results:
        xy,yaw=offsets[row['event']]
        has=row['xy_m'] is not None
        row['fitted_bias_mm']=math.dist(row['xy_m'],xy)*1000. if has else None
        row['fitted_bias_deg']=abs(math.degrees(math.remainder(row['yaw_rad']-yaw,math.tau))) if has else None
    return dict(version=mj.__version__,maps=len(maps),inclinations=len(oracle),
                frames=frames,rays=rays,unequal=wrong,max_delta_mm=maxdiff)


def sweep_case(job):
    scene,entry,stamp,z,prior,goal=job
    gate=GeometryGate(scene)
    frame=dict(stamp_ms=int(stamp),depth_mm=z,calibration=CALIBRATION)
    cases=[]
    for dx in range(-5,86,5):
        r=decide(gate,entry['now_ms'],frame,prior,goal,entry['old_accept'],dx/1000.,True)
        cases.append(dict(event=entry['event'],map_shift_mm=dx,accepted=r['accepted'],
                          discharge=r['discharge'],conflict=r['conflict'],reason=r['reason'],
                          delta_m=r['prior_delta_m'],err_m=r['error_m'],pad_m=r['position_pad_m']))
    return cases


def registration_stress(out,idx,maps,workers):
    with np.load(out/'观测.npz',allow_pickle=False) as a:
        stamps,z,prior,goal=(a[k] for k in ('stamp_ms','depth_mm','prior','goal'))
    jobs=[(maps[e['sid']],e,stamps[2*i],z[2*i],prior[2*i],goal[2*i]) for i,e in enumerate(idx)
          if e['group']=='common_bias']
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return [v for batch in pool.map(sweep_case,jobs,chunksize=2) for v in batch]


def summarize(rows):
    groups=[];per_room=[]
    for group in (*HOLD_SET,'goal_init'):
        block=[r for r in rows if r['group']==group]
        for mode in ('old_accept','accepted','discharge'):
            if group=='goal_init' and mode=='discharge':continue
            for cond in CONDITIONS if mode!='old_accept' else ['native']:
                batch=[r for r in block if r['condition']==cond]
                stats=count(batch,mode)
                extras=dict(solved=None,conflict=None,reason=None,xy_p95_mm=None,yaw_p95_deg=None,
                            xy_max_mm=None,yaw_max_deg=None)
                if mode!='old_accept':
                    fitted=[r for r in batch if r['xy_m'] is not None]
                    extras.update(solved=len(fitted),
                        conflict=None if group=='goal_init' else sum(r['conflict'] for r in fitted),
                        reason=str(dict(Counter(r['reason'] for r in batch))))
                    if fitted:
                        for k,unit in [('xy','mm'),('yaw','deg')]:
                            val=[r['fitted_bias_'+unit] for r in fitted]
                            extras[k+'_p95_'+unit]=float(np.percentile(val,95))
                            extras[k+'_max_'+unit]=float(max(val))
                groups.append(dict(group=group,condition=cond,decision=mode,**stats,**extras))
                if cond=='native':
                    for room in sorted({r['sid'] for r in batch}):
                        small=[r for r in batch if r['sid']==room]
                        for model in sorted({r['model'] for r in small}):
                            cases=[r for r in small if r['model']==model]
                            per_room.append(dict(group=group,sid=room,model=model,decision=mode,
                                **count(cases,mode)))
    return groups,per_room


def register_stats(sweep):
    return [dict(map_shift_mm=dx,decision=mode,**count([r for r in sweep if r['map_shift_mm']==dx],mode))
            for dx in sorted({r['map_shift_mm'] for r in sweep}) for mode in ('accepted','discharge')]


def audit(out,source,workers):
    # Independent process reruns input hashes and the complete veto from stored historical frames.
    maps,meta,idx,frames,score,ref=construct(source)
    need(read(out/'地图.json')==maps and read(out/'原件.json')==ref and
         read(out/'回执提议.json')==idx and read(out/'裁判.json')==score,'source mismatch')
    need([{k:str(v) for k,v in d.items()} for d in meta]==records(out/'逐圈来源.csv'),'trial index mismatch')
    with np.load(out/'观测.npz',allow_pickle=False) as a:
        for k,rebuilt in zip(('stamp_ms','depth_mm','prior','goal'),zip(*frames)):
            np.testing.assert_array_equal(a[k],np.asarray(rebuilt))
    rows=read(out/'几何决策.json')
    need(rows==replay(out,workers),'decision replay mismatch')
    sweep=registration_stress(out,idx,maps,workers)
    for row in rows+sweep:
        row.update(score[row['event']])
    for row in rows:
        need(not row['accepted'] or row['old_accept'],'promoted invalid receipt')
        need(not row['discharge'] or row['accepted'],'bypassed veto')
    for row in sweep:
        if row['map_shift_mm'] in (0,65):
            control=rows[len(CONDITIONS)*row['event']+(0 if row['map_shift_mm']==0 else 6)]
            need((row['accepted'],row['discharge'])==(control['accepted'],control['discharge']),'wrong shift')
    oracle=scan_reference(source,out,maps,idx,rows)
    groups,rooms=summarize(rows)
    sweep_stats=register_stats(sweep)
    summary=dict(inputs=len(ref),trials=len(meta),proposals=len(idx),decisions=len(rows),
                 missing=sum(t['tasks']-t['feedback'] for t in meta),oracle=oracle,
                 groups=groups,sweep=sweep_stats,registration_trials=len(sweep))
    return summary,rows,groups,rooms,sweep,sweep_stats


def main():
    mode,out,src,workers=sys.argv[1:]
    out=Path(out)
    summary,rows,groups,rooms,sweep,sweep_stats=audit(out,Path(src),int(workers))
    files={'逐回执.csv':rows,'按条件.csv':groups,'按图及模型.csv':rooms,'注册误差.csv':sweep_stats,
           '注册误差逐条.csv':sweep}
    if mode=='audit':
        save(out/'汇总.json',summary)
        for file,data in files.items():csv_write(out/file,data)
    elif mode=='verify':
        need(summary==read(out/'汇总.json'),'summary changed')
        for file,data in files.items():
            expected=[{k:str(v) if v is not None else '' for k,v in row.items()} for row in data]
            need(expected==records(out/file),file+' changed')
    else:raise ValueError('unknown mode')
    print(mode,{k:v for k,v in summary.items() if k not in ('groups','sweep')})


if __name__=='__main__':main()
