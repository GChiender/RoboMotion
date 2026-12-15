"""Causal free-running control and separate MIT replay across the historical slow and fast clips."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import gzip,json,sys
import numpy as np
from s2r.identify import sample
from s2r_contact import history,full,transfer,policy_closed,tune
from s2r_transfer import timed
from s2r_recheck.support import require,sha,write,MS
from . import grid


def before(t,x,start):
    m=(t<start)&(t>=start-2000*MS)
    ticks=t[m][1:][np.any(np.diff(x[m,:,:6],axis=0)!=0,axis=(1,2))]
    require(len(ticks)>=75 and np.all(np.diff(ticks)>0),'few leading ticks')
    phase=np.median((ticks-start+5*MS)%(10*MS)-5*MS)
    return int(round((phase-1.5*MS)/500000)*500000)


def edges(t,x):
    require(len(t)==len(x) and np.isfinite(x).all() and not np.any(x[:,:2]) and
            np.all(np.diff(t)>0) and np.max(np.diff(t))<=100*MS,'not pure yaw or command gap')
    ids=np.flatnonzero(x[:,2])
    require(len(ids)>0 and ids[0]>0 and ids[-1]+1<len(t) and np.all(np.diff(ids)==1)
        and np.all(x[ids,2]==x[ids[0],2]) and abs(abs(x[ids[0],2])-.18)<1.e-6,'different turns')
    return t[ids[0]],t[ids[-1]+1]


def read(src,rawpath,prev,folder,prior,n,correct):
    if n.startswith('C'):
        meta=json.loads((src/'inputs.json').read_text())['data'][n]
        p=prev/meta['source']
        require(sha(p)==meta['source_sha256'],'old robot')
        raw,_=history.convert(p)
        cmd=folder/p.stem/'data/arbitrated_se2.jsonl.gz'
        with gzip.open(cmd) as f:rows=list(map(json.loads,f))
        u=raw['cmd_board_ns']=np.array([r['send_time_ns'] for r in rows],np.int64)
        x=raw['cmd']=np.array([[r[k] for k in ('x','y','yaw')] for r in rows])
        a,b=edges(u,x)
        require((x[u.searchsorted(a),2]>0)==('L' in n),'wrong direction')
        t=raw['imu_board_ns']
        ts=np.arange(a-200*MS,min(b+1500*MS,t[-1],u[-1]),20*MS,dtype=np.int64)
        y=sample(t,raw['imu'],u,x[:,2],ts,np.array([[a,b]]))
        with np.load(prior/(p.stem+'_v2.npz')) as f:
            for key in ('board','command','rate','angle'):
                np.testing.assert_array_equal(y[key],f[key if key!='angle' else 'observed'])
        proof=dict(cmd=sha(cmd),raw=sha(p),prior=True)
    else:
        raw=timed.load_raw(rawpath)
        y=timed.group(raw,int(n[1])-1)
        proof=dict(cmd=sha(rawpath),raw=sha(rawpath),prior=True)
    ts=y['board']
    delta=before(raw['target_board_ns'],raw['target'],ts[0]) if correct else 0
    ts=ts+delta
    for k,lim in [('state',4),('target',4),('imu',10),('cmd',100)]:
        t=raw[k+'_board_ns']
        left=t.searchsorted(ts[0]-(3000*MS if k=='cmd' else 0),'right')-1
        right=t.searchsorted(ts[-1])+1
        require(left>=0 and right<=len(t) and np.diff(t[left:right]).max()<=lim*MS,'missing '+k)
    if correct:
        y=sample(raw['imu_board_ns'],raw['imu'],raw['cmd_board_ns'],raw['cmd'][:,2],ts,y['edges'])
    return raw,y,delta,proof


def sim(job):
    args,stage,out,n,tag,w,p,correct,lag=job
    raw,y,delta,proof=read(*args,n,correct)
    setter=transfer.set_spin
    def install(m,params):
        setter(m,params)
        grid.apply(m,p)
    def make(d,t,unused):
        with patch.object(transfer,'set_spin',install):
            return transfer.Independent(d,t,w,'sr9')
    with patch.object(timed,'Aligned',make):
        actor=policy_closed.free(policy_closed.bare(raw),y['board'],lag,'hold')
    score,v=timed.compare(actor,y,raw)
    if n.startswith('CR'):score['right']=score.pop('left')
    if not correct and n.startswith('D') and tag!='contact':
        with np.load(stage/'整段核验'/('auto'+n[1]+'_'+('original' if tag=='sr9' else 'wheel')+'.npz')) as f:
            for k in v:np.testing.assert_array_equal(v[k],f[k])
    path=out/f'{n}_{tag}_{int(correct)}.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,**v,delay_ticks=actor.delay,shaped=actor.shaped,walk=actor.walking,
                            command=y['command'],edges=y['edges'])
    return dict(score,name=n,tag=tag,phase=int(correct),delta_ms=delta/MS,
                proof=proof,file=path.name,sha256=sha(path))


def mit(job):
    *a,contact=job
    old=tune.make
    def make(*args):
        bot,p=old(*args)
        grid.apply(bot.model,contact)
        return bot,p
    with patch.object(tune,'make',make):return full.motion(a)


def run(src,rawpath,prev,folder,prior,pol,frozen,out):
    inputs=(src,rawpath,prev,folder,prior)
    cases=['D1','D2','CL2','CL3','CR1','CR2']
    params=json.loads(frozen.read_text())['models']
    lag=json.loads((pol/'freeze.json').read_text())['guard_us']
    old=json.loads((src/'inputs.json').read_text())['data']
    for n in cases:
        for mode in (False,True):print(n,mode,read(*inputs,n,mode)[2])
    out.mkdir()
    write(out/'design.json',dict(model=sha(frozen),script=sha(Path(__file__)),clock=sha(pol/'freeze.json'),
        lag=lag,cases=cases,phases=['original','leading ticks only'],sr9=list(tune.BASE)))
    jobs=[(inputs,src.parent,out,n,tag,*params[tag],c,lag) for n in cases
          for c in (False,True) for tag in ('sr9','wheel','contact')]
    w,p=params['contact']
    with ProcessPoolExecutor(max_workers=6) as pool:
        results=list(pool.map(sim,jobs))
        write(out/'policy.json',results)
        rows=[]
        for r in results:
            info={k:r[k] for k in ('name','tag','phase','delta_ms','pass_count','yaw_rmse_deg','final_error_deg',
                'worst_leg_rmse','worst_wheel_rmse','tilt_error_deg','tilt_error_peak_deg','stable','peak_drift_m')}
            print(*info.values())
            for n,v in zip(r['joint_order'],r['per_axis_rmse_rad_or_rad_s']):
                rows.append(dict(**info,gyro_max=max(r['gyro_xyz_rmse']),joint=n,rmse=v))
        grid.csv_out(out/'自主对照.csv',rows)
        replay=list(pool.map(mit,[(src,rawpath,prev,old,out,'contact',n,w,list(tune.BASE),p)
                                  for n in cases+['D1R','D2R']]))
    grid.csv_out(out/'连续积分.csv',[r[0] for r in replay])
    grid.csv_out(out/'前段对照.csv',[v for r in replay for v in r[1]])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
