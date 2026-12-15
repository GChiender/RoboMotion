"""Post hoc motion falsification. All model choices are already fixed before these calculations."""
from pathlib import Path
import sys
import numpy as np
from .roll import prepare,lat,HERE,real,require,predict,MS,WHEELS,sha
from .parameters import screen,columns
from .patrol import FIX,DYNAMIC
from .run import TURN
from s2r_station.lateral_math import held
from concurrent.futures import ProcessPoolExecutor

PROFILES=('SR9',FIX,DYNAMIC)
GUARDS=('post_leg','post_wheel','post_gyro','post_yaw_deg','post_tilt_deg')
TURN_FIELDS=('leg_rmse','wheel_rmse','gyro_rmse','yaw_rmse_deg','tilt_deg')
def folder(base,k,arm):
    sub=base/'变速' if arm==DYNAMIC else base
    if k in TURN:return sub/'转向' if arm==DYNAMIC else sub
    return sub/('左移' if k in lat.NAMES[:2] else '右移')
def select(group,table,k,arm):
    return [r for r in real.load_rows(group/(table+'.csv')) if r['clip']==k and r['arm']==arm]

def leader(rows,col):
    points=[(float(row[col]),row['channel'][:2]) for row in rows if row[col]!='']
    if len(points)!=4:raise ValueError('incomplete wheel timing')
    t=min(x[0] for x in points)
    return '+'.join(sorted([k for v,k in points if v==t]))

def onset(rows):
    require(len(rows)==22,'edges')
    feet=[v for v in rows if v['channel'].endswith('_foot_joint')]
    return leader(feet,'real_hi_ms'),leader(feet,'same_hi_ms')

def quality(x,y):
    require(x.shape==y.shape and len(x)>0 and x.shape[1]==4 and np.isfinite(x+y).all(),'shape')
    active=abs(x)>.05
    predicted=abs(y)>.05
    hit=active&predicted
    return dict(samples=int(x.size),active=int(active.sum()),called=int(predicted.sum()),
        hit=int(hit.sum()),signed_hit=int((hit&(x*y>0)).sum()),
        misses=int((active&~predicted).sum()),false=int((predicted&~active).sum()),
        actual_zero_rmse=real.rms(x),pred_rmse=real.rms(y-x),signal_rmse=real.rms((y-x)[active]) if active.any() else None,
        zero_signal_rmse=real.rms(x[active]) if active.any() else None)

def assess(key):
    clip,arm=key
    from .decay import worker
    from . import decay
    from unittest.mock import patch
    parent=folder(BASE,clip,arm)
    row,=select(parent,'评估',clip,arm)
    pred,=select(parent,'预测',clip,arm)
    edges=select(parent,'边沿',clip,arm)
    ref,sim=onset(edges)
    captures=[]
    def collect(k,n,inputs):
        p=predict(k,n,inputs)
        captures.append(p)
        if arm==DYNAMIC:predict(k,n,inputs,True)
        return {}
    if arm==DYNAMIC:
        decay.INPUTS=INPUTS
        with patch.object(decay,'clip',collect):worker((clip,arm))
    else:collect(clip,arm,INPUTS)
    r,a,z,d,_=captures[0]
    require(real.fingerprint(z['history'])==pred['state_sha'] and real.fingerprint(d)==pred['signal_sha'],'rerun')
    begin=int(pred['on'])
    step=a['t'][0]+np.arange(len(z['history']))*500000
    board=r['send_ns']
    order=columns([s[:2] for s in r['joint_names'][3::4]])
    results=[]
    for name,start,end in [('entry',0,300),('transition',300,630)]:
        ix=(board>=begin+start*MS)&(board<begin+end*MS)
        y=held(step,z['history'][:,38:],board[ix],500000)
        x=r['dq'][ix,3::4][:,order]
        result=quality(x,y)
        if name=='entry':
            require(abs(result['pred_rmse']-float(row['first_rms']))<1e-12,'clock')
        results.append(dict(clip=clip,arm=arm,phase=name,real_first=ref,sim_first=sim,same_first=int(ref==sim),
            **result))
    return results

def compare(base,n):
    global INPUTS,BASE
    INPUTS=prepare();BASE=base
    with ProcessPoolExecutor(n) as pool:
        raw=[r for batch in pool.map(assess,[(k,u) for k in lat.NAMES for u in PROFILES]) for r in batch]
    real.table(base/'首轮.csv',raw)
    comparisons=[]
    for clip in (*lat.NAMES,*TURN):
        turn=clip in TURN
        candidates=[select(folder(base,clip,u),'转向' if turn else '评估',clip,u)[0] for u in PROFILES]
        fields=TURN_FIELDS if turn else GUARDS
        old=[float(candidates[0][f]) for f in fields]
        for item in candidates:
            arm=item['arm']
            current=[float(item[f]) for f in fields]
            worst=max(y/x for x,y in zip(old,current))
            ok=screen(old,current)
            comparisons.append(dict(clip=clip,arm=arm,scope='turn' if turn else 'post',
                peak_ratio=worst,screen10=int(ok),fails='|'.join(f for f,x,y in zip(fields,old,current) if y>1.1*x),
                **dict(zip(['leg','wheel','gyro','yaw','tilt'],current))))
    real.table(base/'退化.csv',comparisons)
    results=[]
    for u in PROFILES:
        direction=[]
        for subset in [lat.NAMES[:2],lat.NAMES[2:],lat.NAMES]:
            trials=[select(folder(base,k,u),'评估',k,u)[0] for k in subset]
            evidence=[r for r in raw if r['arm']==u and r['phase']=='entry' and r['clip'] in subset]
            rec=dict(arm=u,split='all' if len(subset)==4 else 'left' if subset[0]==lat.NAMES[0] else 'right')
            rec.update({f:np.mean([float(r[f]) for r in trials]) for f in ('group_mae','axis_mae','first_rms','post_wheel')})
            rec.update({f:sum(int(r[f]) for r in trials) for f in ('within','uncertain','outside','unknown')})
            rec.update({f:sum(int(r[f]) for r in evidence) for f in ('samples','active','called','hit','signed_hit','misses','false','same_first')})
            for f in ('signal_rmse','zero_signal_rmse','actual_zero_rmse'):
                weights=[r['samples' if f=='actual_zero_rmse' else 'active'] for r in evidence]
                rec[f]=np.sqrt(np.average([r[f]**2 for r in evidence],weights=weights))
            rec['alert_clips']=sum(1-r['screen10'] for r in comparisons if r['arm']==u and r['clip'] in subset)
            rec['alert_turns']=sum(1-r['screen10'] for r in comparisons if r['arm']==u and r['clip'] in TURN)
            results.append(rec)
    real.table(base/'迁移.csv',results)
    require(all(r['within']<64 for r in results if r['split']=='all'),'unexpected pass')
    print('MATCH 12 trials, keep SR9 as reference')

if __name__=='__main__':compare(Path(sys.argv[1]),int(sys.argv[2]))
