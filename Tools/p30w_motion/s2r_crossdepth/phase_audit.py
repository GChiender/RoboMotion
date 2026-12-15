"""Post-selection controls, separate from the frozen ranking."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean
import numpy as np
from .phase_run import trial,records,extract,OLD,FIT,WHEELS,require,real,MS,sha,output,base
from .phase_hub import proxy,interpolate

def support(case,results):
    name,on,off,r,a,perm,*_=case
    item,=[x for x in results if x['key']==name and float(x['arm'])==0]
    offset=np.r_[[float(item[w+'_q0']) for w in WHEELS],np.zeros(8)]
    times=r['send_ns']
    l=times.searchsorted(on)
    h=times.searchsorted(int(base.source(name)['cutoff_ns']),'right')
    pre=times.searchsorted(on-40*MS)
    out=[]
    for stage,lo,hi in [('quiet',pre-(h-l),pre),('hold',l,h)]:
        t=times[lo:hi]
        require(len(t)==h-l and lo>=0,'missing support')
        if stage=='quiet':
            k=r['cmd_t'].searchsorted(t[0],'right')-1
            require(k>=0 and not r['cmd'][k:r['cmd_t'].searchsorted(t[-1],'right')].any(),'prior command')
        q=r['q'][lo:hi][:,perm[:12]]-offset
        dq=r['dq'][lo:hi][:,perm[-4:]]
        if stage=='quiet':require(np.abs(dq).max()<=.05,'not quiet')
        ticks=r['raw_imu_send_ns']
        left=ticks.searchsorted(t[0]-10*MS)-1
        right=ticks.searchsorted(t[-1]+10*MS)+1
        require(left>=0 and right<=len(ticks) and np.diff(ticks[left:right]).max()<=10*MS,'IMU support')
        for shift in (-10,-5,0,5,10,'frozen'):
            pose=interpolate(ticks[left:right],r['raw_imu'][left:right][:,[9,6,7,8]],t+(0 if shift=='frozen' else shift)*MS)
            if shift=='frozen':pose[:]=pose[0].copy()
            cur=proxy(t,q,dq,pose)
            for j,w in enumerate(WHEELS):
                out.append(dict(clip=name,axis=w,stage=stage,shift=str(shift),n=len(t),first_ns=int(t[0]),
                          last_ns=int(t[-1]),**{k:real.rms(v[:,j]) for k,v in cur.items()}))
    return out

def test(path):
    ranking=real.load_rows(path/'排序.csv')
    alt=sorted([r for r in ranking if float(r['arm'])>=.25],key=lambda v:float(v['cost']))[1]
    cfg=json.loads((path/'冻结.json').read_text())
    require(sha(path/'标定.csv')==cfg['scores'] and cfg['balanced']==cfg['hold']==8 and float(alt['arm'])==4,'changed selection')
    raw,_=records()
    cases=[extract(*j) for j in raw]
    runtime=real.load_rows(path/'运行.csv')
    data=[row for case in cases for row in support(case,runtime)]
    baseline={(r['clip'],r['axis']):r for r in real.load_rows(path/'几何.csv') if float(r['arm'])==0}
    for row in data:
        if row['stage']=='hold' and row['shift']=='0':
            ref=baseline[row['clip'],row['axis']]
            require(row['residual']==float(ref['residual_real']),'geometry mismatch')
    output(path,'偏移',data)
    with ProcessPoolExecutor(3) as pool:
        blocks=list(pool.map(trial,[(c,4.) for c in [None]+cases[2:]]))
    for label in blocks[0]:
        output(path,'补充'+label,sum((x[label] for x in blocks),[]))


def summarize(path):
    def combined(label):
        return real.load_rows(path/(label+'.csv'))+real.load_rows(path/('补充'+label+'.csv'))
    models=(0.,.01,8.,'taper',4.)
    def table(label):
        data=combined(label)
        return {m:([x for x in data if float(x['arm'])==m] if m!='taper' else real.load_rows(OLD/('正式/衰减'+label+'.csv'))) for m in models}
    full,hold,opening=(
        table('自由'),table('保持'),table('初动'))
    wheel={m:([x for x in combined('逐轮') if float(x['arm'])==m] if m!='taper' else real.load_rows(OLD/'正式/衰减检验.csv')) for m in models}
    geo=combined('几何')
    periods=real.load_rows(path/'偏移.csv')
    def group(r):
        return 'D' if r['clip'].startswith('D') else 'fit' if r['clip'] in FIT else 'C'
    def avg(r,k):return mean(float(x[k]) for x in r) if r else None
    def rms(r,k):return mean(float(x[k])**2 for x in r)**.5
    def key(x):return x['clip'],x['axis']
    common=set.intersection(*({key(x) for x in opening[m] if int(x['compatible'])} for m in (0.,.01,8.)))
    scores=[]
    survey=[]
    for g,count in [('fit',2),('C',6),('D',4)]:
        for m in models:
            def take(t):return [x for x in t[m] if group(x)==g]
            f,h,e,w=map(take,[full,hold,opening,wheel])
            require(len(f)==count and len(e)==4*count and len(w)==4*len(h),'missing trials')
            diff=[abs(float(x['diff_ms'])) for x in e if x['diff_ms']]
            same=[abs(float(x['diff_ms'])) for x in e if int(x['compatible']) and key(x) in common]
            scores.append(dict(group_id=g,arm=m,clips=len(f),hold=avg(h,'wheel_rmse'),extra=sum(int(x['extra']) for x in w) if w else None,
              miss=sum(int(x['miss']) for x in w) if w else None,seen=len(diff),mae_ms=mean(diff) if diff else None,
              compatible=sum(int(x['compatible']) for x in e),within=sum(x['screen']=='within' for x in e),
              common=len(same),common_mae=mean(same) if same else None,
              **{k:avg(f,k) for k in ('wheel_rmse','leg_rmse','gyro_rmse','tilt_rmse_deg','yaw_rmse_deg')}))
        if g=='D':continue
        defs=('leg','calf','thigh','hub','carrier','demand','wheel','residual')
        for arm in (0.,.01,8.,4.):
            data=[x for x in geo if group(x)==g and float(x['arm'])==arm]
            require(len(data)==4*count,'hub sample')
            for name,field in [('sim','_sim'),('difference','_error')]:
                survey.append(dict(group_id=g,source=name,arm=arm,stage='hold',shift='0',n=len(data),
                    **{k:rms(data,k+field) for k in defs},zero_effect=rms(data,'nominal_diff')))
        for stage in ('quiet','hold'):
            for shift in ('0','-10','-5','5','10','frozen'):
                data=[x for x in periods if group(x)==g and x['shift']==shift and x['stage']==stage]
                require(len(data)==4*count,'timing support')
                survey.append(dict(group_id=g,source='record',arm=None,stage=stage,shift=shift,n=len(data),
                    **{k:rms(data,k) for k in defs},zero_effect=None))
    output(path,'汇总',scores)
    output(path,'轮心汇总',survey)

if __name__=="__main__":
    test(Path(sys.argv[1]))
    summarize(Path(sys.argv[1]))
