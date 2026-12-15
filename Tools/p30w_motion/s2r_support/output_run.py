"""Replay the frozen SR9 plant and estimate effort *after* integration, observationally."""
from pathlib import Path
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from unittest.mock import patch
import json
import numpy as np
from s2r_response.drive_read import segment,NAMES
from s2r_wheelhold.roll import Monitor
from .torque_run import write
from .plant import HERE,AXES,STEP,engine,BASE,real,sha
from .output import MS,LEG,RATIO,latch,render,require

ROOT=HERE.parent
LOCK=ROOT/'torque/正式/冻结.json'
PIN='48e4db28970d9d48ad67476e2ce3109dfa36f728228986cd915cdd98ab531016'
REF={'迁移':'9a80e43edc887913c0b8a5ddd7d5d69d2b237945e2715a927794199a3c4838d0',
     '标定':'af0f4cfac43fd213a452622edf6fd0951422acb7bae9134d4ae2674188971015'}


def simulate(key):
    archive=HERE/('迁移' if key=='D12' else '标定')/'试验.csv'
    require(sha(archive)==REF[archive.parent.name] and sha(LOCK)==PIN,'locked references')
    receipt,=(r for r in real.load_rows(archive) if r['clip']==key and r['logged']=='none' and
              float(r['joint'])==2. and float(r['imu'])==5.)
    original,advance=Monitor.setup,Monitor.step
    buf={}
    def setup(mon,runner,*args):
        val=original(mon,runner,*args)
        buf.update(limit=runner.world.limit.copy(),ids=np.asarray(runner.world.vi),act=np.zeros((len(mon.log),16)))
        return val
    def tap(mon,m,d):
        advance(mon,m,d)
        if mon.ready:
            buf['act'][mon.i-1]=d.qfrc_actuator[buf['ids']]
    with patch.object(Monitor,'setup',setup),patch.object(Monitor,'step',tap):
        a,r,p,z,log,cut=engine(key,BASE,0,False)
    q=z['history']
    require(not log and cut<a['t'][0] and real.fingerprint(q)==receipt['history'] and
        real.fingerprint(z['mit'])==receipt['control'] and list(r['joint_names'])==NAMES and
        [NAMES[j] for j in p]==list(AXES),'reference identity')
    start,end=map(int,a['t'][[0,-1]])
    step=start+np.arange(len(q))*STEP
    rev=np.argsort(p)
    channels=[]
    for clock in (r['send_ns'],r['raw_target_send_ns']):
        channels.append(clock[(clock>=start)&(clock<end)])
    t,x=channels
    use=latch(step,t,STEP)
    x=x[x>=z["tick"][0]]  # no pre-start target or future substitution
    published=latch(z['tick'],x,10*MS)
    state=np.stack([q[use,10:26][:,rev],q[use,26:42][:,rev]],axis=-1)
    mit=z['mit'][published][:,rev,:6]
    effort=buf['act'][use[64:]][:,rev]
    model=json.loads(LOCK.read_text())['model']
    estimates=dict(raw=effort,scaled=RATIO*effort,**render(state,t,mit,x,model))
    # Real joint values enter scoring only after the predictions are complete.
    observed=segment(key,r,a)
    np.testing.assert_array_equal(observed['t'],t)
    target=observed['e'][64:]
    prefix=t[64:]-start
    rows=[]
    groups=dict(leg=LEG,wheel=~LEG,RR=np.isin(np.arange(16),[12,13,14]))
    groups.update({k:np.arange(16)==i for i,k in enumerate(NAMES)})
    for phase,ix in [('all',prefix>=0),('first400',prefix<400*MS),('first4',prefix<4000*MS),
                    *[(f'sec{i}',prefix//1_000_000_000==i) for i in np.unique(prefix//1_000_000_000)]]:
        for axis,mask in groups.items():
            if phase.startswith('sec') and axis in NAMES:
                continue
            truth=target[ix][:,mask]
            for k,v in estimates.items():
                pred=v[ix][:,mask]
                err=pred-truth
                rows.append(dict(key=key,phase=phase,axis=axis,model=k,n=err.size,
                     observed=real.rms(truth),predicted=real.rms(pred),rmse=real.rms(err),
                     peak=abs(err).max(),bias=err.mean()))
    proof=dict(key=key,steps=len(q),seed=int(cut),start=start,end=end,first=t[64],count=len(t)-64,
            raw=real.fingerprint(effort),model=real.fingerprint(estimates['history']),
            state=receipt['history'],command=receipt['control'],goal=real.fingerprint(target),
            count_mit=len(x),max_state_age_ns=max(t-step[use]),max_mit_age_ns=max(x-z['tick'][published]),
            simultaneous_hold=int(np.all(np.diff(state[:,LEG,:],axis=0)==0,axis=(1,2)).sum()))
    # Independent check of all scored actuator samples.
    tq=step[use[64:]]
    age=np.repeat([4*MS,0],[4,12])
    kk=z['tick'].searchsorted(tq[:,None]-age,'right')-1
    require(kk.min()>=0,'no torque history')
    duty=z['mit'][kk,np.arange(16)]
    rp,rv,ff,kp,kd,limit=np.moveaxis(duty,-1,0)
    limit=np.minimum(limit,buf['limit'])
    y=q[use[64:]]
    tau=np.clip(ff+kp*(rp-y[:,10:26])+kd*(rv-y[:,26:42]),-limit,limit)[:,rev]
    np.testing.assert_allclose(effort,tau,rtol=0,atol=1e-10)
    regular=np.arange(z['tick'][0],end,2*MS)
    u=z['mit'][latch(z['tick'],regular,10*MS)][:,rev,:6]
    alt=render(state,t,u,regular,model)
    guards=[]
    for group in ('leg','wheel','RR'):
        mask=groups[group]
        for model_id,v in alt.items():
            guards.append(dict(key=key,axis=group,model=model_id,
                frames=len(v),pd_max_abs=np.max(abs(effort-tau)),
                native=real.rms((estimates[model_id]-target)[:,mask]),
                uniform=real.rms((v-target)[:,mask]),difference=real.rms((v-estimates[model_id])[:,mask])))
    return proof,rows,guards


def execute(dest):
    with ProcessPoolExecutor(3) as pool:
        data=list(pool.map(simulate,['D12','CL2','CL3','CR1','CR2']))
    dest.mkdir()
    write(dest,'来源',[r for r,_,_ in data])
    write(dest,'对照',[r for _,rows,_ in data for r in rows])
    write(dest,'相位',[r for _,_,rows in data for r in rows])
    from .output_report import report
    (dest/"报告.md").write_text(report(dest))
    print('PASS',sum(a['steps'] for a,_,_ in data),sum(a['count'] for a,_,_ in data))


def main():
    parser=ArgumentParser()
    parser.add_argument('dest',type=Path)
    parser.add_argument('--verify',action='store_true')
    args=parser.parse_args()
    if not args.verify:
        execute(args.dest)
        return
    with TemporaryDirectory() as d:
        path=Path(d)/'copy'
        execute(path)
        for file in path.iterdir():
            require(sha(file)==sha(args.dest/file.name),'mismatch '+file.name)


if __name__=='__main__':
    main()
