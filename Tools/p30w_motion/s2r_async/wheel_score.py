"""Offline scoring only. Recorded torque and motion never feed the estimator."""
from collections import defaultdict
from pathlib import Path
import sys
import numpy as np
from s2r_dispatch.initial import block_weights
from .wheel_run import read,sha,csv_out,write,s,require,H,STEP,MS
from .wheel import gains,held,SPECS

CLOSED=[0,16,17,18]
def rms(x):return np.mean(x*x)**.5

def electrical(raw,x,name):
    a=x['start']
    require(np.all(np.diff(a)==200*MS),'grid')
    t=raw['state_board_ns']
    use=(t>=a[0])&(t<a[-1]+200*MS)
    tm=t[use]
    wheel=raw['state'][use,3::4]
    require(np.all(wheel[:,:,5]==4096) and not np.any(wheel[:,:,6]),'health')
    vel,effort=wheel[:,:,1],wheel[:,:,2]
    u=raw['target_board_ns']
    cmd=raw['target'][:,3::4,:6]
    for dt in [0,5,5.5,6]:
        h=tm-int(dt*MS)
        lag=h-u[u.searchsorted(h,'right')-1]
        require(lag.max()<=4*MS,'command gap')
        y=held(u,cmd,h)
        require(np.all(y[:,:,[0,2,3]]==0) and np.all(y[:,:,4]==3),'drive')
        v=y[:,:,1]
        x0=3*(v-vel)
        for j,key in enumerate([*raw['joint_names'][3::4],'all']):
            cols=slice(j,j+1) if j<4 else slice(None)
            a0,b0=x0[:,cols],effort[:,cols]
            slope=(a0*b0).sum()/(a0*a0).sum()
            yield dict(segment=name,axis=key,ms=dt,count=b0.size,start=int(tm[0]),last=int(tm[-1]),
                request_rms=rms(v[:,cols]),v_rms=rms(vel[:,cols]),feedback_rms=rms(b0),
                slope=slope,full_rmse=rms(b0-a0),half_rmse=rms(b0-.5*a0),residual_rmse=rms(b0-slope*a0),
                corr=np.corrcoef(a0.ravel(),b0.ravel())[0,1],proxy_work_J=np.sum(b0[:-1]*vel[:-1,cols]*np.diff(tm)[:,None])*1e-9)

def loss(x):
    sim=x['sim'][:,:,1:]
    pred=np.concatenate([sim[:,:,:,10:22],sim[:,:,:,38:42],sim[:,:,:,7:10]],3)
    obs=x['actual']
    truth=np.concatenate([obs[:,:,:12,0],obs[:,:,12:,1],x['gyro']],2)
    return pred-truth[:,None]

def signed(e,tag,weights):
    # N by 19 MSEs of one endpoint. Block-resample AFTER computing the paired differences.
    l=e.T
    g4=gains(l[:16])
    g3=gains(l[[0,1,2,3,12,13,14,15]])
    vals=dict(zip(('wheel','leg','delay','motor'),g4))
    vals.update(dict(zip(('wheel3','leg3','physics3'),g3)))
    for n,k in (('sr9',0),('fit',12)):
        a,b,c,d=l[k:k+4]
        vals[n+'_wheel']=.5*(a-b+c-d)
        vals[n+'_leg']=.5*(a-c+b-d)
        vals[n+'_all']=a-d
    vals.update(residual=l[15],base=l[0],feedback=l[12]-l[18],autonomous=l[0]-l[18],same_target=l[3]-l[15])
    np.testing.assert_allclose(g4.sum(0)+l[15],l[0],atol=1e-12)
    np.testing.assert_allclose(g3.sum(0)+l[15],l[0],atol=1e-12)
    for key,v in vals.items():
        lo,hi=np.percentile(weights@v/len(v),[2.5,97.5])
        yield dict(**tag,effect=key,mse=v.mean(),lo=lo,hi=hi)

def run(inputs,out):
    stages=[out/'开发',out/'复验']
    results,axis,attr,logs,eff,targets,direct=[],[],[],[],[],[],[]
    for folder in stages:
        groups=defaultdict(list)
        for rec in read(folder/'轨迹.csv'):
            path=folder/rec['file']
            require(sha(path)==rec['sha256'],'changed')
            with np.load(path)as z:x=dict(z)
            require(tuple(x['models'])==SPECS and (x['last']<x['start'][:,None]).all(),'scope')
            raw,b=s.state.source(inputs,rec['source'])
            np.testing.assert_array_equal(x['axes'],b['axis_names'])
            labels=[*x['axes'],'gx','gy','gz']
            e=loss(x)
            groups[rec['source']].append((rec['segment'],e))
            eff.extend(electrical(raw,x,rec['segment']))
            for j,at in enumerate(x['start']):
                for k in (4,9):
                    logs.append(dict(segment=rec['segment'],start=at,ms=(k+1)*20,age_ms=x['age'][j,k]/MS,
                        **{m:rms(e[j,idx,k,12:16]) for idx,m in enumerate(SPECS)}))
            for idx,m in enumerate(CLOSED):
                y=x['mit'] if idx==0 else x['other_mit'][:,idx-1]
                sim=np.stack([a[slots.searchsorted(H)-1] for slots,a in zip(x['ticks'],y)])
                diff=sim-x['target']
                for k in range(10):
                    for j,label in enumerate(labels[12:16]):
                        q=diff[:,k,12+j,1]
                        targets.append(dict(segment=rec['segment'],ms=20*(k+1),model=SPECS[m],axis=label,
                            rmse=rms(q),bias=q.mean(),feedback_rmse=rms(e[:,m,k,12+j])))
        for group,items in groups.items():
            e=np.concatenate([entry[1] for entry in items])
            reps=block_weights([len(entry[1]) for entry in items])
            for seg,v in items:
                for k in (4,9):
                    direct.append(dict(segment=seg,windows=len(v),ms=(k+1)*20,
                        **{m:rms(v[:,j,k,12:16]) for j,m in enumerate(SPECS)}))
            for k in range(10):
                meta=dict(stage=folder.name,source=group,windows=len(e),ms=20*(k+1))
                for j,m in enumerate(SPECS):
                    d=e[:,j,k]
                    head=dict(**meta,model=m,autonomous=int(j in CLOSED))
                    r=np.mean(d**2,axis=0)**.5
                    results.append(dict(**head,wheel=rms(d[:,12:16]),leg=rms(d[:,:12]),gyro=rms(d[:,16:]),
                        n_wheel=int(sum(r[12:16]<=.15)),n_leg=int(sum(r[:12]<=.02)),n_gyro=int(sum(r[16:]<=.05))))
                    for label,rm,bias,limit in zip(labels,r,d.mean(0),[.02]*12+[.15]*4+[.05]*3):
                        axis.append(dict(**head,axis=label,rmse=rm,bias=bias,limit=limit,passed=int(rm<=limit)))
                if k in [4,9]:
                    sq=e[:,:,k,12:16]**2
                    for col,label in enumerate([*labels[12:16],'all']):
                        inp=sq[:,:,col] if col<4 else sq.mean(2)
                        attr.extend(signed(inp,dict(**meta,axis=label),reps))
                    print(group,20*(k+1),np.sqrt(sq.mean((0,2))).round(4))
    files=dict(分组=results,分轴=axis,分解=attr,逐窗=logs,回读=eff,目标=targets,方向=direct)
    for key,rows in files.items():
        csv_out(out/(key+'.csv'),rows)
    write(out/'统计.json',dict(code=sha(Path(__file__)),counts={k:len(v) for k,v in files.items()},
        bootstrap=2000,block=5,inputs=[sha(p/'轨迹.csv') for p in stages],models=SPECS))
if __name__=='__main__':
    *files,dest=map(Path,sys.argv[1:])
    run(tuple(files),dest)
