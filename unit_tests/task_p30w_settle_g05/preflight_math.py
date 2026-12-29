"""Arithmetic fixtures for the proposed 18-tick window. No draws, backward pass or optimizer."""
import json,sys,math
import numpy as np
import torch
from torch import nn
from measure import ROOT,tl
from preflight import frozen,BEFORE
from core_v02 import residual_ppo as ppo
from kl_rule import proposed_rate
from importlib.util import spec_from_file_location,module_from_spec
def load_protocol():
    spec=spec_from_file_location("frozen_g05_protocol",ROOT.parent/"task_p30w_core_v02/ppo/protocol.py")
    mod=module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod
gaussian_kl=load_protocol().gaussian_kl

@torch.inference_mode()
def check():
    jobs=frozen()
    assert len(jobs)==600
    params=json.loads((BEFORE/'design.json').read_text())['proposed']
    gamma=params['gamma'];lam=params['lambda']
    a,b=params['profiles_per_round'],params['slowdown_ticks']
    assert (a,b)==(50,18)
    seq=torch.arange(a*b,dtype=torch.float64).reshape(a,b)
    # Separable synthetic terminal fees and mixed signs. No trajectory or policy.
    reward=torch.sin(seq/11)
    reward[:,-1]-=torch.arange(a)
    value=torch.cos(seq/7)
    advantage=ppo.gae(reward,value,gamma=gamma,lam=lam)
    delta=reward-value
    delta[:,:-1]+=gamma*value[:,1:]
    oracle=torch.stack([sum(delta[:,k]*(gamma*lam)**(k-s)for k in range(s,b)) for s in range(b)],dim=1)
    torch.testing.assert_close(advantage,oracle,rtol=1e-13,atol=1e-13)
    # A final cost belongs to this maneuver only. Other rows do not move.
    changed=reward.clone();changed[1,-1]-=3.
    diff=ppo.gae(changed,value,gamma=gamma,lam=lam)-advantage
    expected=torch.zeros_like(diff)
    expected[1]=-3.*(gamma*lam)**torch.arange(b-1,-1,-1,dtype=torch.float64)
    torch.testing.assert_close(diff,expected,rtol=1.e-13,atol=1.e-13)
    mask=torch.zeros_like(reward,dtype=torch.bool);mask[:,-1]=True
    tests=0
    for fault in ['truncated','missing_final','premature','deterministic']:
        inputs={'terminated':mask.clone(),'truncated':torch.zeros_like(mask),'sampled':torch.ones_like(mask)}
        if fault=='truncated':inputs['truncated'][0,-1]=True
        elif fault=='missing_final':inputs['terminated'][0,-1]=False
        elif fault=='premature':inputs['terminated'][0,0]=True
        else:inputs['sampled'][0,1]=False
        try:ppo._samples(inputs)
        except ValueError:tests+=1
        else:raise AssertionError(fault)
    assert tests==4
    x,y,z,d=params['network']
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(params['seed'])
        network=nn.Sequential(nn.Linear(x,y),nn.Tanh(),nn.Linear(y,z),nn.Tanh(),nn.Linear(z,d)).double()
        for param in network[-1].parameters():param.zero_()
        network.eval()
    obs=torch.sin(torch.arange(12*x,dtype=torch.float64).reshape(12,x))
    dist,v=ppo.distribution(network,obs)
    assert not torch.count_nonzero(v) and not torch.count_nonzero(dist.mean)
    raw=torch.cos(torch.arange(12*(d-1),dtype=torch.float64).reshape(12,d-1))
    sig=params['sigma']
    closed=-.5*(raw/sig).square().sum(1)-(d-1)*math.log(math.sqrt(2*math.pi)*sig)
    torch.testing.assert_close(closed,dist.log_prob(raw),rtol=1.e-13,atol=1.e-13)
    torch.testing.assert_close(gaussian_kl(0.*raw,raw),.5*(raw/sig).square().sum(1))
    # Deliberately cross both clipping faces for both signs.
    ratio=torch.tensor([.55,.8,.95,1.,1.2,1.5]*2,dtype=torch.float64)
    adv=torch.tensor([1.]*6+[-1.]*6,dtype=torch.float64)
    target=torch.arange(12,dtype=torch.float64)/10.
    old=closed-ratio.log()
    loss,kl=ppo.loss(network,obs,raw,old,adv,target)
    expected_loss=-sum([.55,.8,.95,1,1.2,1.2,-.8,-.8,-.95,-1,-1.2,-1.5])/12+params['critic_weight']*target.square().mean()
    torch.testing.assert_close(loss,expected_loss,rtol=1.e-12,atol=1.e-12)
    torch.testing.assert_close(kl,(ratio-1.-ratio.log()).mean(),rtol=1.e-12,atol=1.e-12)
    hard=params['sample_kl_hard'];low,high=params['kl_soft']
    lr=params['adam_lr_initial']
    assert proposed_rate(lr,low,hard)==proposed_rate(lr,high,hard)==lr
    assert proposed_rate(lr,math.nextafter(high,1.),0.)==lr/1.5
    assert proposed_rate(1e-5,math.nextafter(low,0.),0.)==1e-5*1.5
    assert proposed_rate(1e-5,.1,0)==1e-5 and proposed_rate(lr,.001,0)==lr
    rejected=0
    for bad in [(lr,.003,math.nextafter(hard,1.)),(lr,.003,.032498),(lr,-.001,0),(.00031,0,0),(1.e-6,0,0),
                (lr,0,float('nan')),(lr,float('inf'),0),(float('nan'),0,0)]:
        try:proposed_rate(*bad)
        except FloatingPointError:rejected+=1
        else:raise AssertionError('did not stop')
    return dict(only_fixtures=True,gaussian_axes=d-1,shape=params['network'],rows=a,ticks=b,
        bad_batches=tests,invalid_kl=rejected,gae_max_diff=float((advantage-oracle).abs().max()),
        analytic_vs_logp_max=float((closed-dist.log_prob(raw)).abs().max()),hard=hard,
        samples=0,updates=0,optimizer_created=False,checkpoint_loaded=False)

if __name__=='__main__':
    d=check()
    tl.dump(ROOT/sys.argv[1],d);print(d)
