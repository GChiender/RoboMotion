"""Causal angular-velocity observation sensitivity. Scores always use unfiltered physics."""
from pathlib import Path
from unittest.mock import patch
import json,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from . import brake_sim as s,brake_score as score
from .brake_sim import p,b,e,NEED,BASE,q,FIELDS,PLAN
TAU=(0.,2.5,5.,10.,20.)
DOC=PLAN.with_name('filter.md')


def filtered(samples,k,tau):
    NEED(tau in TAU and 0<=k<len(samples),'filter')
    x=np.asarray(samples[:k+1])
    NEED(x.shape==(k+1,3) and np.isfinite(x).all(),'data')
    if not tau:return x[-1]
    beta=np.exp(-.5/tau)
    a=beta**np.arange(k,-1,-1)
    a[1:]*=1.-beta
    return a@x


def candidate(eng,at,order,names,par,h,profile,pair,delay,tau):
    data=[]
    record=b.record
    def store(a):
        z=record(a)
        data.append(z)
        return z
    class Filter(b.Feed):
        def action(self,walking,w,down,pos,vel,speed,past=None):
            if len(data)>1:
                k=len(data)-11
                NEED(np.array_equal(data[k][7:10],w),'gyro index')
                w=filtered(np.asarray(data)[:,7:10],k,tau)
            return super().action(walking,w,down,pos,vel,speed,past)
    with patch.object(b,'Feed',Filter),patch.object(b,'record',store):
        z,clip=s.roll(eng,at,order,names,par,h,profile,pair,delay,(10,4))
    return z,clip


def job(args):
    key,at,pre,order,par,folder,modes=args
    lag,errs,phases,pair,profile,h=s.prefix(pre,at,order)
    eng=p.s.world()
    names=[e.AXES[i] for i in order]
    values=dict(axes=names)
    for mode in modes:
        delay,phase=s.schedule(mode,lag,phases)
        NEED(phase==(10,4),'fixed phase')
        for tau in TAU:
            label=mode+'_t%02d'%int(2*tau)
            z,clip=candidate(eng,at,order,names,par,h,profile,pair,delay,tau)
            values[label+'_clip']=clip
            for n in ('commands','H','loads','dense','tape'):
                values[label+'_'+n]=z[n]
    with (folder/(key+'.npz')).open('xb')as f:np.savez_compressed(f,**values)
    return key

def choice(rows,labels):
    by={(r['case'],r['mode']):r for r in rows}
    NEED(set(by)=={(k,m) for k in q.TRAIN for m in labels} and len(by)==len(rows),'dev only')
    table=[]
    for m in labels:
        vec=np.mean([[by[k,m][f]/by[k,BASE+'_t00'][f]for f in FIELDS]for k in q.TRAIN],axis=0)
        table.append(dict(mode=m,**dict(zip(FIELDS,vec)),score=vec.mean(),eligible=int(max(vec)<=1.05)))
    results=[min((r for r in table if r['eligible']),key=lambda r:r[field])['mode']for field in ('score','mit')]
    return table,results

def run(o,main,old,out,group):
    folder=out/('gyro_'+group)
    folder.mkdir()
    modes=[BASE,score.frozen(out)[0]]
    labels=[m+'_t%02d'%int(2*t)for m in modes for t in TAU]
    cases=q.TRAIN if group=='dev' else q.REVIEW
    freeze=out/'角速冻结.json'
    if group=='review':
        selection=json.loads(freeze.read_text())
        NEED(selection['report']==e.sha(out/'gyro_dev/选择.csv')and selection['code']==e.sha(Path(__file__))
            and selection['plan']==e.sha(DOC),'configuration')
        best=selection['best']
    par0=np.array(json.loads((o/'原厂策略闭环/坡度辨识01/冻结.json').read_text())['estimate']['full'])
    jobs=[]
    for k,r,j,order,path in q.events(main,old):
        if k not in cases:continue
        at=r['target_board_ns'][j]
        par=par0.copy()
        if k in q.C:par[4:]=par[2:4]
        jobs.append((k,at,s.history.cut(r,at),order,par,folder,modes))
    with ProcessPoolExecutor(4)as pool:NEED(tuple(pool.map(job,jobs))==cases,'coverage')
    eng=p.s.world();rows=[];axes=[];windows=[];ticks=[]
    for k,r,j,order,path in q.events(main,old):
        if k not in cases:continue
        with np.load(folder/(k+'.npz')) as z,np.load(out/group/(k+'.npz')) as prior:
            at=r['target_board_ns'][j]
            ref=r['target'][q.ids(r,j)][:,order,:6]
            real=p.truth(r,at,order,eng.world,prior['par'])
            it=r['imu_board_ns'];imu=r['imu'][(it>at)&(it<=at+200*q.MS)]
            for mode in modes:
                for n in ('commands','H','loads','dense','tape'):
                    np.testing.assert_array_equal(z[mode+'_t00_'+n],prior[mode+'_'+n])
            for label in labels:
                a,x,y,d=score.group(k,z,real,ref,imu,label)
                rows.append(a);axes.extend(x);windows.extend(y);ticks.extend(d)
    if group=='dev':
        table,best=choice(rows,labels)
        e.table(folder/'选择.csv',table)
        e.write(freeze,dict(best=best,report=e.sha(folder/'选择.csv'),plan=e.sha(DOC),code=e.sha(Path(__file__))))
    print('frozen',best)
    for label in dict.fromkeys([BASE+'_t00',modes[1]+'_t00',*best]):
        sub=[r for r in rows if r['mode']==label]
        print(group,label,*[round(np.mean([r[f] for r in sub]),6) for f in (*FIELDS,'gap20','gap60')])
    for name,table in [('误差',rows),('分段',windows),('逐轴',axes),('指令',ticks)]:e.table(folder/(name+'.csv'),table)

if __name__=='__main__':run(*map(Path,sys.argv[1:5]),sys.argv[5])
