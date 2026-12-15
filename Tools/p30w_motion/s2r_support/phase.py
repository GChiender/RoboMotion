"""Board-signal diagnostic. Only historical observations enter the ONNX comparison."""
from itertools import product
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,json
from s2r_contact.policy_forecast import Feed,prior
from .plant import (FIT,BASE,source,previous,engine,sim,base,MS,np,AXES,require,real,
                    save,sha,load,HERE)
GRID=list(product((0,1000,1450,2000,2500),(0,1000,1450,2000,2500,5000,5500)))
REF=(0,-1)
def stream(key,configs):
    a,r,p,z,log,prev=engine(key,BASE,0,True)
    with TemporaryDirectory() as tmp, patch.object(sim.prior.past,'HERE',Path(tmp)):
        seed=sim.prior.inputs('D1' if key.startswith('D') else key,r,a)
    k=log['fired']
    tick=z['tick'][k]
    mt,it,jt=r['raw_target_send_ns'],r['raw_imu_send_ns'],r['send_ns']
    last=previous(mt,tick,reserve=MS)
    actual=log['actual'][k]
    np.testing.assert_array_equal(actual,r['raw_target'][last+1][:,p,:6])
    old=r['raw_target'][last][:,p,:6]
    rows=[];samples=[];cache={}
    driver=prior.Driver('zero')
    for j,g in configs:
        sj=previous(jt,tick,reserve=j*1000,limit=7*MS)
        si=previous(it,tick,skip=int(g==-1),reserve=max(0,g)*1000,limit=16*MS)
        key2=real.fingerprint(sj,si)
        ages=np.c_[tick-jt[sj],tick-it[si]]
        require(np.min(ages)>0 and np.all(mt[last]<tick-MS),'lookahead')
        if key2 not in cache:
            driver.walk.reset();driver.stand.reset()
            driver.mode=False
            driver.stand._previous=seed['action'].copy()
            driver.stand._history=seed['history'].copy()
            f=Feed(driver,'limited',seed['anchor'].copy())
            pred=[]
            down=sim.prior.past._gravity(r['raw_imu'][si])
            for i,u in enumerate(k):
                q=r['q'][sj[i],p];dq=r['dq'][sj[i],p]
                pred.append(f.action(z['walk'][u],r['raw_imu'][si[i],3:6],down[i],q,dq,z['shaped'][u],old[i]))
            cache[key2]=np.array(pred)
        predicted=cache[key2]
        delta=np.abs(predicted-actual)
        good=(delta<=np.array([1e-6,1e-5,1e-8,1e-8,1e-8,1e-8])).all(axis=(1,2))
        row=dict(clip=key,joint_us=j,imu_us=g,n=len(k),hits=int(good.sum()),missed=int((~good).sum()),
            leg=real.rms(delta[:,:12,0]),wheel=real.rms(delta[:,12:,1]),age_q_ms=np.median(ages[:,0])/MS,
            age_imu_ms=np.median(ages[:,1])/MS,inputs=key2,targets=real.fingerprint(predicted))
        rows.append(row)
        if len(configs)<=2:
            samples.extend(dict(clip=key,joint_us=j,imu_us=g,update=i,tick=tick[i],joint=jt[sj[i]],imu=it[si[i]],
                previous=mt[last[i]],paired=mt[last[i]+1],hit=int(good[i]),leg_peak=max(delta[i,:12,0]),
                wheel_peak=max(delta[i,12:,1])) for i in range(len(k)))
    return rows,samples

def calibration(rows):
    totals=[]
    for j,g in GRID:
        panel=[r for r in rows if (r['joint_us'],r['imu_us'])==(j,g)]
        require(len(panel)==len(FIT) and set(x['clip'] for x in panel)==set(FIT),'C only')
        totals.append(dict(joint_us=j,imu_us=g,hits=sum(r['hits'] for r in panel),
            n=sum(r['n'] for r in panel),distance=abs(j-1450)+abs(g-1450)))
    return min(totals,key=lambda r:(-r['hits'],r['distance'],r['joint_us'],r['imu_us'])),totals

def fit(folder):
    with ProcessPoolExecutor(5) as pool:
        parts=list(pool.map(stream,FIT,[[REF,*GRID]]*len(FIT)))
    rows=[r for a,_ in parts for r in a]
    fixed,scores=calibration(rows)
    folder.mkdir()
    save(folder,'标定',rows);save(folder,'候选',scores)
    note=dict(code=sha(Path(__file__)),plan=sha(HERE/'timing.md'),source=sha(folder/'标定.csv'),result=fixed)
    with (folder/'冻结.json').open('x') as f:json.dump(note,f,indent=2,ensure_ascii=False)
    print(fixed,flush=True)

def check(folder):
    note=load(folder/'冻结.json');fixed=note['result']
    require(note['code']==sha(Path(__file__)) and note['source']==sha(folder/'标定.csv') and
        note['plan']==sha(HERE/'timing.md'),'changed')
    choices=[REF,(fixed['joint_us'],fixed['imu_us'])]
    with ProcessPoolExecutor(4) as pool:
        parts=list(pool.map(stream,(*FIT,'D7','D9'),[choices]*7))
    rows=[r for a,_ in parts for r in a]
    previous_table=real.load_rows(folder/'标定.csv')
    diag=real.load_rows(folder.parent/'信号/试验.csv')
    for r in rows:
        if r['clip'] in FIT:
            require({k:str(v) for k,v in r.items()} in previous_table,'repetition')
        if r['clip'] in ('C184','D7','D9') and r['imu_us']==-1:
            ref,=[x for x in diag if x['clip']==r['clip'] and x['mask']=='63']
            require(r['hits']==int(ref['matches']) and abs(r['leg']-float(ref['mit_leg']))<1e-10 and
                     abs(r['wheel']-float(ref['mit_wheel']))<1e-10,'independent verification')
    save(folder,'复验',rows);save(folder,'明细',[r for _,a in parts for r in a])
    for r in rows:print(r['clip'],r['imu_us'],r['hits'],r['n'],r['age_q_ms'],r['age_imu_ms'])
if __name__=='__main__':{'fit':fit,'check':check}[sys.argv[1]](Path(sys.argv[2]))
