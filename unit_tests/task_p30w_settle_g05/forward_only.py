"""Deterministic network and reward wiring on the nominal MuJoCo history. No sampling."""
import sys,json
from hashlib import sha256
import numpy as np
import mujoco as mj
from concurrent.futures import ProcessPoolExecutor
from preflight import frozen,contract,bind,BEFORE
from measure import ROOT,tl,rows

PARAM=json.loads((BEFORE/'design.json').read_text())['proposed']
def nominal():
    base=rows(ROOT/'verified/preflight/mid.csv')
    return [(job,d)for job,d in zip(frozen(),base,strict=True)if job[-1]==PARAM['nominal_mu']]

def observe(data):
    (idx,c,mu),r=data
    seq=contract.rep.plan(c)[0]
    with bind(False):
        score,d=contract.run_ref(seq,c,mu,False)
    h=sha256()
    for a in d.values():h.update(a.tobytes())
    if h.hexdigest()!=r['trace_sha']or score['clips']or score['limits']or not score['stop_ok']:
        raise ValueError('out of contract')
    v=d['qvel'];q=d['qpos']
    obs=d['obs'][-93:-75].copy()
    series=[]
    mat=np.empty(9)
    for t in range(-93,-75):
        mj.mju_quat2Mat(mat,q[t,3:7])
        x,y,_=mat.reshape(3,3).T@v[t,:3]
        series.append((x/.4)**2+(y/.16)**2+((v[t,5]-seq[t])/.36)**2)
    # qpos includes the end of a tick. The score uses the BEGINNING of
    # each of the 75 zero ticks. No bootstrap from a later episode.
    a,b,cq,e=q[-94:-1,3:7].T
    azimuth=np.unwrap(np.arctan2(2*(a*e+b*cq),1-2*(cq*cq+e*e)))
    goal=seq[-93:-75].sum()*.02
    arc=(azimuth[18:]-azimuth[0]-goal)/PARAM['yaw_normalizer_rad']
    tail=(arc@arc)/75+np.median(arc[-25:])**2
    speed=np.linalg.norm(v[-1,:3])/.03+np.linalg.norm(v[-1,3:6])/.06
    cost=np.asarray(series)
    cost[-1]+=tail+speed
    ret=-(cost @ np.power(PARAM['gamma'],np.arange(18)))
    delta=abs(ret-float(r['discounted_return']))
    if not (delta<1e-8 and abs(sum(cost)-float(r['total']))<1.e-8):
        raise ValueError(('cost reconstruction',idx,ret,r['discounted_return']))
    return dict(case=idx,group=int(r['block']),sha=h.hexdigest(),return_delta=delta,
        observation_sha=sha256(obs.tobytes()).hexdigest(),cost=float(cost.sum()),last_cost=cost[-1],discounted=ret),obs,-cost

def check_forward(data,allow_subset=False):
    import torch
    from torch import nn
    from core_v02 import residual_ppo as ppo
    labels,features,rewards=zip(*data)
    if not allow_subset and [(d['case'],d['group'])for d in labels]!=[(j,j//50+1)for j in range(200)]:raise ValueError('profile order or missing group')
    x=torch.from_numpy(np.stack(features))
    score=torch.from_numpy(np.stack(rewards))
    if x.shape!=(len(data),18,271) or score.shape!=(len(data),18)or not torch.isfinite(x).all()or not torch.isfinite(score).all():
        raise ValueError('incomplete inputs')
    a,b,c,d=PARAM['network']
    with torch.inference_mode(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(PARAM['seed'])
        net=nn.Sequential(nn.Linear(a,b),nn.Tanh(),nn.Linear(b,c),nn.Tanh(),nn.Linear(c,d)).eval()
        for w in net[-1].parameters():w.zero_()
        before=[w.clone()for w in net.parameters()]
        dist,value=ppo.distribution(net,x)
        mean=dist.mean
        if torch.count_nonzero(mean)or torch.count_nonzero(value) or mean.shape!=(len(data),18,16):raise ValueError('nonzero mean or value')
        advantages=ppo.gae(score,value.double(),gamma=PARAM['gamma'],lam=PARAM['lambda'])
        expected=torch.stack([sum(score[:,k]*(PARAM['gamma']*PARAM['lambda'])**(k-t)for k in range(t,18))for t in range(18)],dim=1)
        torch.testing.assert_close(advantages,expected,atol=1.e-10,rtol=1.e-10)
        try:ppo._samples(dict(sampled=torch.zeros_like(score,dtype=torch.bool)))
        except ValueError as problem:
            if 'stochastic'not in str(problem):raise
        else:raise ValueError('deterministic rows must not qualify as PPO samples')
        for v,w in zip(before,net.parameters(),strict=True):
            if w.grad is not None or not torch.equal(v,w):raise ValueError('network mutated')
        return dict(profiles=len(data),input_shape=list(x.shape),output_shape=list(mean.shape),deterministic_refused=True,
            actions=int(torch.count_nonzero(mean)),value_nonzero=int(torch.count_nonzero(value)),optimizer=False,updates=0,samples=0,
            largest_return_difference=max(r['return_delta'] for r in labels),largest_gae_difference=float((advantages-expected).abs().max()))

if __name__=='__main__':
    path=ROOT/sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2]))as p:results=list(p.map(observe,nominal()))
    result=check_forward(results)
    tl.table(path/'forward.csv',[r[0] for r in results])
    tl.dump(path/'forward.json',result)
    print(result)
