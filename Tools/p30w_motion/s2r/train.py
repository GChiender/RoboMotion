"""Cross-entropy policy search in a causal sensor-response model. CPU only."""
from pathlib import Path
import json,sys,hashlib
import numpy as np
from . import act,transform,episodes,DT,settled
from .identify import write
BASE=[2.,0.,0.,.035]
def batch(model,theta,cases,*,trace=False):
    params=np.asarray(theta,dtype=float)
    n=len(params)
    goal,gain,lag,vision_lag,gyro_bias=cases
    steps=5
    # At 10 Hz, each action is held for five 20-ms simulation samples.
    # Group taps by input block and lag to exactly integrate the FIR per period.
    kern=np.array([model['positive'],model['negative']])
    kernel=np.zeros((3,2,5,8))
    for delay in range(3):
        for i in range(5):
            for k in range(kern.shape[1]):
                kernel[delay,:,i,(k+delay+4-i)//5]+=kern[:,k]
    lookup=kernel[lag.astype(int)]
    hist=np.zeros((n,len(goal),8))
    yaw=np.zeros(hist.shape[:2])
    rate=yaw.copy();prev=yaw.copy();old=yaw.copy();memory=yaw.copy()
    log=[]
    for j in range(50):
        e=goal-np.where(vision_lag>0,old,yaw)
        u=act(e,rate+gyro_bias,memory,params.T[:,:,None])
        old=yaw
        hist[:,:,1:]=hist[:,:,:-1].copy()
        hist[:,:,0]=transform(u,model['anchors'])
        omega=gain[None,:,None]*(np.einsum('abc,bdc->abd',np.maximum(hist,0),lookup[:,0])
                                  +np.einsum('abc,bdc->abd',np.minimum(hist,0),lookup[:,1]))
        rate=omega[:,:,-1]
        yaw=yaw+omega.sum(axis=-1)*DT
        log.append((goal-yaw,rate,u,u-prev))
        memory=.5*memory+.5*u;prev=u
    err,speed,cmd,change=np.moveaxis(np.array(log),1,0)
    lost=np.mean(abs(err[-5:]),axis=0)*8+.35*np.mean(abs(err),axis=0)
    lost+=.7*np.max(np.maximum(-err*np.sign(goal),0),axis=0)
    lost+=.015*np.sum(abs(change),axis=0)+.4*np.mean(abs(speed[-5:]),axis=0)
    if trace:return dict(error=err,rate=speed,cmd=cmd,loss=lost,cases=cases,theta=params)
    return lost.mean(axis=-1)

def summary(d,i):
    errors=np.degrees(np.abs(d['error'][-1,i]))
    good=[settled(e,r) for e,r in zip(d['error'][:,i].T,d['rate'][:,i].T)]
    return dict(n=len(errors),passed=sum(good),mean_terminal_deg=float(errors.mean()),
        median_terminal_deg=float(np.median(errors)),p95_terminal_deg=float(np.percentile(errors,95)),
        max_terminal_deg=float(errors.max()),loss=float(d['loss'][i].mean()))

def run(root):
    folder=root/'运动策略';folder.mkdir(exist_ok=True)
    path=root/'转向模型/model_v2.json'
    model=json.loads(path.read_text())
    rng=np.random.default_rng(301)
    mu=np.array([3.3,.15,.19,.035])
    sigma=np.array([1.7,.15,.17,.025])
    track=[]
    for i in range(12):
        params=np.clip(rng.normal(mu,sigma,(48,4)),[.6,0.,0.,.001],[10.,.55,.55,.11])
        params[0]=mu
        loss=batch(model,params,episodes(301+i*101,24))
        winners=params[np.argsort(loss)[:8]]
        mu=winners.mean(0);sigma=.8*winners.std(0)+.2*sigma
        track.append(dict(iteration=i,score=float(loss.min()),mean=mu.tolist(),std=sigma.tolist(),
                          params=params.tolist(),losses=loss.tolist()))
        print(i,mu.round(4),round(loss.min(),4),flush=True)
    write(folder/'training.json',track)
    write(folder/'policy.json',dict(model_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),algorithm='CEM',
          seed=301,params=mu.tolist(),baseline=BASE,dt=.1,action='normalized yaw only',training_episodes=12*48*24,
          valid_for='simulation only',parameter_order=['kp','rate_lead_s','command_memory','deadband_rad']))
    result=batch(model,[BASE,mu],episodes(302,480),trace=True)
    np.savez_compressed(folder/'holdout_rollouts.npz',**result)
    metrics=dict(baseline=summary(result,0),trained=summary(result,1))
    write(folder/'metrics.json',metrics)
    print(metrics)
if __name__=='__main__':run(Path(sys.argv[1]))
