"""Compute the one-step position test and the counterfactual offline timing controls."""
from .motion_run import (dr,COAST,coast_source,read,save,write,sha,json,AXES,TRAIN,TEST,LEADS,
    ProcessPoolExecutor,STEP,LAG,held,placement,replay,real,coast,HERE,verify,check,Path,sys)
from .motion_delay import bracket
import numpy as np

ARMS=('base','advance','future_q','future_qv')

def pins():
    return {p.name:sha(p) for p in (HERE/'反馈核对.md',Path(__file__),Path(__file__).with_name('motion_delay.py'))}

def test_clip(item):
    key,dest=item
    w,ids=dr.world()
    refs={(int(r['lead']),r['arm']):r for r in read(dest/'回放.csv')
          if r['key']==key and r['arm'] in ARMS[:2]}
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    hold=int(row['hold'])
    sign=int(row['sign'])
    rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    check(not any(x['unequal'] for x in mirror),'raw conflicts')
    jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
    perm=dr.b.base.order(dr.b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    i,l=it.searchsorted([hold,hold+400_000_000])
    t=it[i:l+1]
    truth=coast.angles(t,imu[i:l+1])[:,0]*sign
    times=jt[slice(*jt.searchsorted([hold,hold+400_000_000]))]
    detail=[]
    rows=[]
    for lead in LEADS:
        ref=refs[lead,'base']
        stamp=int(ref['seed'])
        ii=it.searchsorted(stamp)
        jj=jt.searchsorted(stamp,'right')-1
        left,right=jt[jj:jj+2]
        check(it[ii]==stamp and left==int(ref['feedback']),'pair')
        old,new=j[jj:jj+2,:,:2]
        pred,interp,v,e0,e1,e2=bracket(left,right,stamp,old,new)
        tag=dict(key=key,lead=lead,seed=stamp,left=left,right=right,age_ns=stamp-left,span_ns=right-left,
                 raw=real.fingerprint(jt[jj:jj+2],j[jj:jj+2,:,:2]))
        for a,name in enumerate(AXES):
            detail.append(dict(**tag,axis=name,group='leg' if a<12 else 'wheel',q=old[a,0],v=old[a,1],
                q1=new[a,0],v1=new[a,1],prediction=pred[a],interp=interp[a],interp_v=v[a],
                held_err=e0[a],next_err=e1[a],interp_err=e2[a]))
        grid=np.arange(stamp,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        target=real.fingerprint(grid,tape)
        check(target==ref['target'] and str(truth[-1])==ref['measured'],'tape')
        candidate=(old, np.c_[pred,old[:,1]], np.c_[interp,old[:,1]], np.c_[interp,v])
        for arm,initial in zip(ARMS,candidate,strict=True):
            origin=placement(w,ids,imu[ii],initial)
            x,tau=replay(w,origin,tape)
            view=x[grid.searchsorted(t,'right')-1]
            angles=coast.angles(t,np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]])[:,0]*sign
            trace=real.fingerprint(x,tau)
            err=angles[-1]-truth[-1]
            if arm in ARMS[:2]:
                check(trace==refs[lead,arm]['trace'] and str(err)==refs[lead,arm]['err'],'control replay')
            rows.append(dict(**tag,arm=arm,uses_after=int(arm in ARMS[2:]),latest=right if arm in ARMS[2:] else left,
                target=target,trace=trace,sim=angles[-1],measured=truth[-1],err=err,abs_deg=abs(err)))
    check(locks==json.loads((COAST/'补充来源.json').read_text()),'changed input')
    return detail,rows

def freeze(dest):
    return dict(source=sha(dest/'回放.csv'),code=pins(),train=list(TRAIN),development=list(TEST),
           methods=list(ARMS),axes=sha(dest/'反馈C组.csv'),runs=sha(dest/'校时C组.csv'))

def run(dest):
    verify()
    check(json.loads((HERE/'delay.json').read_text())==pins(),'fixed timing study')
    detail=[]
    rows=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            if keys==TEST:
                check(json.loads((dest/'反馈冻结.json').read_text())==freeze(dest),'C timing')
            for key,(axes,outputs) in zip(keys,pool.map(test_clip,[(k,dest) for k in keys]),strict=True):
                print(key,len(outputs),flush=True)
                detail.extend(axes)
                rows.extend(outputs)
            if keys==TRAIN:
                save(dest/'反馈C组.csv',detail)
                save(dest/'校时C组.csv',rows)
                write(dest/'反馈冻结.json',freeze(dest))
                print('frozen',sha(dest/'反馈冻结.json'),flush=True)
    check(len(rows)==208 and len(detail)==832,'timing scope')
    save(dest/'反馈.csv',detail)
    save(dest/'校时.csv',rows)

if __name__=='__main__':run(Path(sys.argv[1]))
