"""Counterfactual leg and wheel contributions under the same, immutable MIT target tape."""
import numpy as np
from .motion_run import (dr,COAST,coast_source,read,save,write,sha,json,AXES,TRAIN,TEST,LEADS,
    ProcessPoolExecutor,STEP,LAG,held,placement,replay,real,coast,HERE,verify,check,Path,sys,advance)
from .motion_credit import GROUPS,shares

def pins():
    source=Path(__file__).parents[1]/'s2r_camloop/encoder.py'
    check(sha(source)=='e978b3b6be41034701243470e8215d651e136e5af11b4a25dde599bd62bfd3b4','encoder convention')
    return {f.name:sha(f) for f in (source,HERE/'分摊.md',Path(__file__),Path(__file__).with_name('motion_credit.py'))}

def evaluate(item):
    key,dest=item
    w,ids=dr.world()
    refs={(int(r['lead']),r['arm']):r for r in read(dest/'回放.csv')
          if r['key']==key and r['arm'] in ('base','advance')}
    row,=[r for r in read(COAST/'动作.csv') if r['grade']=='全段' and r['key']==key]
    locks=json.loads((COAST/'补充来源.json').read_text())
    hold=int(row['hold'])
    sign=int(row['sign'])
    rec,mirror=coast_source.read(dict(session=key[0],on=int(row['on'])),int(row['limit']),locks)
    check(not any(x['unequal'] for x in mirror),'raw conflicts')
    jt,j,_=rec['state'];it,imu,_=rec['imu'];mt,u,_=rec['target']
    perm=dr.b.base.order(dr.b.NAMES,AXES)
    j=j[:,perm];u=u[:,perm]
    check(all(name.startswith(GROUPS[n%4]) for n,name in enumerate(AXES)), 'axis mapping')
    i,l=it.searchsorted([hold,hold+400_000_000])
    t=it[i:l+1]
    truth=coast.angles(t,imu[i:l+1])[:,0]*sign
    times=jt[slice(*jt.searchsorted([hold,hold+400_000_000]))]
    data=[]
    attribution=[]
    for lead in LEADS:
        ref=refs[lead,'base']
        stamp=int(ref['seed'])
        ii=it.searchsorted(stamp)
        jj=jt.searchsorted(stamp,'right')-1
        check(it[ii]==stamp and jt[jj]==int(ref['feedback']),'feedback')
        initial=j[jj,:,:2]
        pred=advance(*initial.T,stamp-jt[jj])
        grid=np.arange(stamp,max(t[-1],times[-1])+STEP,STEP,dtype=np.int64)
        tape=held(mt,u[:,:,:6],grid,LAG)
        target=real.fingerprint(grid,tape)
        check(target==ref['target'] and str(truth[-1])==ref['measured'],'MIT and yaw')
        tag=dict(key=key,lead=lead,seed=stamp,feedback=jt[jj],target=target)
        sim=np.empty(32)
        for bits in range(32):
            selected=np.array([bool(bits & (1<<(i%4 if i<12 else 4))) for i in range(16)])
            value=initial.copy()
            value[selected,0]=pred[selected]
            d=placement(w,ids,imu[ii],value)
            support=[]
            def monitor(n,x):
                if n<40:support.append(x.qfrc_constraint[2])
            x,tau=replay(w,d,tape,monitor)
            view=x[grid.searchsorted(t,'right')-1]
            angles=coast.angles(t,np.c_[np.zeros((len(t),3)),view[:,7:10],view[:,[4,5,6,3]]])[:,0]*sign
            sim[bits]=angles[-1]
            trace=real.fingerprint(x,tau)
            err=sim[bits]-truth[-1]
            if bits in (0,31):
                anchor=refs[lead,'advance' if bits else 'base']
                check(anchor['trace']==trace and anchor['err']==str(err) and
                      anchor['sim_force']==str(np.mean(support)),'endpoints')
            data.append(dict(**tag,bits=bits,trace=trace,sim=sim[bits],measured=truth[-1],err=err,
                       force=np.mean(support),proxy=ref['real_force'],origin_z=d.qpos[2]))
        for k,(average,low,high) in enumerate(shares(sim)):
            attribution.append(dict(**tag,group=GROUPS[k],single=sim[1<<k]-sim[0],average=average,
                                    low=low,high=high,total=sim[-1]-sim[0]))
    check(locks==json.loads((COAST/'补充来源.json').read_text()),'source')
    return data,attribution

def freeze(dest):
    return dict(results=sha(dest/'回放.csv'),timing=sha(dest/'反馈.csv'),source=pins(),
             train=list(TRAIN),development=list(TEST),groups=list(GROUPS),
             runs=sha(dest/'组合C组.csv'),credits=sha(dest/'分摊C组.csv'))

def run(dest):
    verify()
    check(json.loads((HERE/'credit.json').read_text())==pins(),'credit design')
    rows=[]
    credits=[]
    with ProcessPoolExecutor(max_workers=4) as pool:
        for keys in (TRAIN,TEST):
            if keys==TEST:check(freeze(dest)==json.loads((dest/'分摊冻结.json').read_text()),'C locked')
            for key,(data,attribution) in zip(keys,pool.map(evaluate,[(k,dest) for k in keys]),strict=True):
                rows.extend(data)
                credits.extend(attribution)
                print(key,len(data),flush=True)
            if keys==TRAIN:
                save(dest/'组合C组.csv',rows)
                save(dest/'分摊C组.csv',credits)
                write(dest/'分摊冻结.json',freeze(dest))
                print('frozen',sha(dest/'分摊冻结.json'),flush=True)
    check(len(rows)==52*32 and len(credits)==52*5,'factorial size')
    save(dest/'组合.csv',rows)
    save(dest/'分摊.csv',credits)

if __name__=='__main__':run(Path(sys.argv[1]))
