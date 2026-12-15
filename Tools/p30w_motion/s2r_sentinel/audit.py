"""Rescore every simulated exposure, pose, permit, delivered range and signed action."""
import math,sys
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_vantage import audit as prior
from s2r_vantage.timing_check import packets,change,difference
from s2r_detour.score import read,sha,require,load
from . import study
from .study import HERE,OLD

save=prior.save
classic=prior.score.classic
measure=prior.measure
baseline=OLD/'路线/both'
baseline_rows={r['site']:r for r in read(OLD/'核验/任务.csv')
               if r['layout']=='both' and r['kind']=='avoid_clear'}


def line(boxes,p,q):
    for l,b,r,t,_ in boxes:
        lo,hi=0.,1.
        for a,z,x,y in ((l,r,p[0],q[0]),(b,t,p[1],q[1])):
            if x==y:
                if x<a or x>z:lo=2
            else:
                u,v=sorted(((a-x)/(y-x),(z-x)/(y-x)))
                lo=max(lo,u)
                hi=min(hi,v)
        if lo<=hi:return False
    return True


def both(t,entries):
    return any(x<t+1440 for x in entries) and any(t+2540<=x<t+3980 for x in entries)


def truth(c,age):
    a,b,visible=classic(c,age)
    u=np.asarray(age)-c['start']
    extra=(u>=-c.get('lead',0))&(u<0)&c['target']
    # The baseline linear world also supplies coordinates before activation.
    return a,b,visible|extra


def sensor(ticks,s,mode,heading):
    for r in ticks:
        seen=False
        if mode!='native' and r['person_x'] is not None:
            p=r['x'],r['y']
            q=r['person_x'],r['person_y']
            v=(q[1]-s['start'][1])*math.cos(heading)-(q[0]-s['start'][0])*math.sin(heading)
            seen=(mode=='wide' or abs(v)<=1.32) and math.dist(p,q)<=3.4+1e-10 and line(s['boxes'],p,q)
        r['additional']=int(seen)
        require(r['range_raw']==(seen or r['range_expected']),'ray mismatch '+str(r))
    t=np.arange(-120,20*len(ticks),20)
    clear=np.array([1]*6+[1-v['range_raw'] for v in ticks])
    require(np.array_equal(~packets(t,clear)[6:],[r['range_received'] for r in ticks]),'range delivery')


def one(args):
    mode,root,cfg,model,key,rec=args
    site,k,a=key
    old=mode=='base'
    sensor_mode=cfg['conditions'][k][site].get('sensor','native')
    x,y=cfg['home']
    u,v=cfg['closures'][site]['legs'][0][0]
    ref=baseline_rows[site]
    def extended(path,q,spec,c,z,body,log,ob,h,scan,arm,cells):
        data,ticks=measure(path,q,spec,c,z,body,log,ob,h,scan,arm,cells)
        sensor(ticks,spec,sensor_mode,math.atan2(v-y,u-x))
        lead=c.get('lead',0)
        if c['target']:
            data['scene_at_ms']=data['appearance_ms']=data['expected_ms']-lead
        def first(*fields):
            return next((r['t'] for r in ticks if any(r[f] for f in fields)),None)
        received=first('range_received')
        rgb=first('rgb','early_alarm')
        onset=first('range_received','rgb','early_alarm')
        require(onset==data['deny_ms'],'sensor stop')
        data.update(sensor=sensor_mode,lead_ms=lead,side=('plus' if c['side']==1 else 'minus') if c['target'] else 'clear',
                    received_ms=received,visual_ms=rgb,empty_trace=ref['trace'],
                    early_ms=difference(data['entry_ms'],onset),
                    reserve_ms=difference(data['entry_ms'],data['stable_ms']))
        n=len(ticks)
        with np.load(OLD/ref['source']) as empty:
            for name in ('mit','command','requested','observations','plant'):
                vec=z[name][:n]
                if name=='mit':require(vec.shape==(n,16,6) and np.isfinite(vec).all(),'actuator')
                idx=change(vec,empty[name][:n])
                d=None if idx is None else idx*20
                data['change_'+name]=d
                require((onset is None and d is None) or (onset is not None and d is not None and d>=onset),
                        str((key,name,d,onset)))
        return data,ticks
    with patch.object(prior.score,'classic',truth),patch.object(prior,'measure',extended):
        groups=prior.one(args)
    row,=groups[0]
    row['source']=('路线/both/' if old else '巡检/')+row['source'].split('/',2)[2]
    row['two_pass']=int(row['target'] and both(row['expected_ms'],[r['start'] for r in groups[4]]))
    row['accepted']=int(row['passed'] and (row['two_pass'] if row['target'] else not row['holds']))
    return groups


def matrix(root,out,n):
    cfg,model=study.design()
    require(load(root/'设计.json')==cfg,'design changed')
    refs={(r['site'],r['kind']):r for r in read(OLD/'核验/任务.csv') if r['layout']=='both'}
    jobs=[]
    for stage,p,spec in [('base',baseline,load(baseline/'设计.json')),('new',root,cfg)]:
        for key,rec in zip(spec['jobs'],load(p/'回执.json'),strict=True):
            if stage=='new' or key[1] in ('avoid_plus','avoid_minus','avoid_clear'):
                jobs.append((stage,p,spec,model,key,rec))
    require(len(jobs)==152,'scope')
    with ProcessPoolExecutor(n) as pool:values=list(pool.map(one,jobs))
    groups=[[r for part in g for r in part] for g in zip(*values,strict=True)]
    for r in groups[0]:
        if r['layout']=='base':
            ref=refs[r['site'],r['kind']]
            for k in ('trace','source','pose','strict','gap_mm','overlap_ms','high_ms','all_still','passed','reason','end_ms'):
                require((str(r[k]) if r[k] is not None else '')==ref[k],'baseline '+k)
        else:require(sha(root.parent/r['source'])==r['trace'],'source')
    require(sum(r['signed'] for r in groups[0])==len(groups[2]) and
            sum(r['episodes'] for r in groups[0])==len(groups[4]),'receipts')
    out.mkdir()
    for name,rows in zip(('任务','签收','点检','时序','入区'),groups,strict=True):
        save(out,name,rows)
        print(name,len(rows),flush=True)


if __name__=='__main__':matrix(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
