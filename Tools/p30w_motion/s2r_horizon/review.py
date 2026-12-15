"""Audit mission traces, command causality, scenario identity, and cross-step effects."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from . import trials as t
from .trials import m,c,require,geometry,gate,csv_out
from s2r_mission import audit
from s2r_mission.branch import read

TABLES=('任务','回执','恢复','点检','判定','决策','逐步')


def verify_arm(arm,native,inside,gains,margin):
    # Recompute threshold and first argmax without calling the controller's decision rule.
    j=max(range(5),key=lambda k:gains[k])
    eligible=native!='base' and inside and gains[j]-gains[0]>.75
    possible=j if eligible else 0
    accept=possible and (native!='screen' or gains[j]-gains[0]>.75+margin)
    expected=possible if accept else 0
    require(arm==expected,'wrong action')
    return possible


def expand(file,arm,margin,info,actions,decisions):
    with np.load(file,allow_pickle=False) as z:
        pose=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        obs=z['observations']
        cmd=z['command']
        require(len(cmd)==len(pose)-1 and cmd.shape[1]==3,'ticks')
    changed=[]
    if actions:
        with np.load(actions) as z:
            vals=z['decision']
            log=z['log']
        require(len(decisions)==len(vals)==info['choices'],'decision inventory')
        for v,r in zip(vals,decisions):
            require(r['arm']==v[2] and r['k']==v[0],'id')
            gains=v[13:18]
            proposed=verify_arm(r['arm'],arm,bool(r['inside']),gains,margin)
            r.update(proposal=proposed,proposed_gain=float(gains[proposed]),suppressed=int(proposed!=r['arm']))
        diff=np.flatnonzero(np.any(log[:,2:5]!=log[:,5:8],axis=1))
        require(len(diff)==info['changes'] and np.all(log[diff,0]==1),'grant')
        changed=list(map(int,obs[diff,1]+1))
    else:
        require(not info['changes'] and not info['selected'] and arm=='base','original')
        for r in decisions:r.update(proposal=0,proposed_gain=0.,suppressed=0)
    info.update(suppressed=sum(r['suppressed'] for r in decisions),changed_steps=len(set(changed)),
                first_step=min(changed) if changed else None,last_step=max(changed) if changed else None)
    return pose,cmd,obs,changed


def single(job):
    o,src,maps,model,period,margin,s,d,arm=job
    history=o/t.HISTORY/'闭环'
    use_new=arm=='screen' or s in geometry.FRESH
    selected=src/arm if use_new else history
    if s in geometry.FRESH:
        base=src/'base/base'
        frozen=base,m.load(base/f'{s}_{d}.json')['entry'],False
    else:frozen=audit.paths(history,o/t.PRIOR,s,d)
    version=t.method(arm)
    kind=gate.factory(margin) if arm=='screen' else c.Terminal
    with patch.object(c,'Terminal',kind),patch.object(audit,'paths',return_value=frozen):
        rows=audit.single((selected,o/t.PRIOR,maps,o/t.CAM,model,period,s,d,version))
    info,acks,resets,photos,arr,choices=rows
    is_old=bool(info['reused'])
    root,entry=frozen[:2] if is_old else (selected/version,m.load(selected/version/f'{s}_{d}.json')['entry'])
    p,f=audit.locate(root,entry)
    file=f/'trace.npz'
    require(info['trace']==m.sha(file) and not file.is_symlink(),'file')
    if use_new:
        info.update(path=(t.TARGET/"任务"/file.relative_to(src)).as_posix(),prior_task=0)
    else:
        info.update(path=file.relative_to(o).as_posix(),prior_task=1)
    require(len(acks)==info['steps'] and sum(r['signed'] for r in photos)==info['signed'],'completion')
    pose,cmd,obs,changed=expand(file,arm,margin,info,None if is_old else p/'actions.npz',choices)
    log=m.load(f/'review.json')
    tasks=log['tasks']
    phases=[]
    for point in arr:
        step=point['step']
        k=point['decision_ms']//20
        idx=step-1
        _,xy,heading,photo=tasks[idx]
        target=np.array(xy)
        k0=point['command_zero_ms']//20
        require(0<=k0<=k<len(pose),'sample')
        z=pose[k];zero=pose[k0]
        pos=1000*(z[:2]-target)
        slip=1000*np.linalg.norm(z[:2]-zero[:2])
        final=np.linalg.norm(pos)
        phases.append(dict(step=step,inspect=int(photo),accepted=point['accepted'],
           ms=k*20,zero_ms=k0*20,target_x=xy[0],target_y=xy[1],heading=heading,x_mm=1000*z[0],y_mm=1000*z[1],
           ex_mm=pos[0],ey_mm=pos[1],err_mm=final,yaw_deg=point['physical_error_deg'],
           zero_slip_mm=slip,zero_yaw_deg=point['after_zero_deg'],speed_mm_s=1000*np.linalg.norm(z[7:9]),
           stop_speed_mm_s=1000*np.linalg.norm(zero[7:9]),changed_ticks=changed.count(step),
           earlier_ticks=sum(i<step for i in changed),previous=max((i for i in changed if i<step),default=None)))
    results=[*rows,phases]
    for group in ([info],*results[1:]):
        for row in group:row.update(method=arm,site=s,model=d,cohort='new' if s in geometry.FRESH else 'seen')
    return results


def check(o,src,out,n):
    maps,model,examples,records,info=t.inputs(o)
    require(info==m.load(src/'冻结.json') and maps==m.load(src/'地图.json'),'configuration')
    require(all(maps==m.load(src/a/t.method(a)/'45/normal/normal/bounded/地图.json') for a in t.ARMS),'map')
    for data,file in [(examples,'留一图.csv'),(records,'新图设计.csv')]:
        require([{k:str(v) for k,v in a.items()} for a in data]==read(src/file),'design table')
    for (s,d,a),row in zip(info['jobs'],m.load(src/'运行.json'),strict=True):
        require(row==m.load(t.csvpath(src,a,s,d)),'manifest')
    pairs=[(s,'sr9') for s in sorted(maps)]+[(s,'fit1') for s in t.old.STRESS]
    jobs=[(o,src,maps,model,info['noise'],info['margin'],s,d,arm) for s,d in pairs for arm in t.ARMS]
    with ProcessPoolExecutor(n) as pool:rows=list(pool.map(single,jobs))
    require(len(rows)==390,'runs')
    out.mkdir()
    for i,key in enumerate(TABLES):
        values=[r[0] for r in rows] if i==0 else [a for r in rows for a in r[i]]
        csv_out(out/(key+'.csv'),values)
        print(key,len(values),flush=True)


if __name__=='__main__':check(*map(Path,sys.argv[1:4]),int(sys.argv[4]))
