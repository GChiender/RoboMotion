"""Report fixed candidates, per-window evidence and paired moving-block sensitivity."""
from pathlib import Path
import sys
import numpy as np
from .initial import MODES,TRAIN,REVIEW,WEIGHTS,block_weights
from .initial_run import load,sha,require,write,csv_out,read,values,agg,P,GYRO,LIMIT,version


def rm(x,axis=None):
    return np.sqrt(np.mean(x*x,axis=axis))


def metrics(d):
    # d: windows by 19 channels
    a=rm(d,0)
    return dict(leg=rm(a[P.LEGS]),wheel=rm(a[P.WHEELS]),gyro=rm(a[16:]),gmax=max(a[16:]),
        leg_max=max(a[P.LEGS]),wheel_max=max(a[P.WHEELS]),passed=sum(a[:16]<=LIMIT[:16]),
        legs_ok=sum(a[P.LEGS]<=LIMIT[P.LEGS]),wheels_ok=sum(a[P.WHEELS]<=LIMIT[P.WHEELS]),
        gyro_ok=sum(a[16:]<=LIMIT[16:]))


def differences(a,b,w):
    # Distributions of paired RMSE differences, not means of per-window RMSE deltas.
    def extend(v):
        m=v*v
        return np.c_[m,m[:,P.LEGS].mean(1),m[:,P.WHEELS].mean(1),m[:,16:].mean(1)]
    before,after=extend(a),extend(b)
    x,y=np.sqrt(before.mean(0)),np.sqrt(after.mean(0))
    v=np.sqrt(w@after/len(b))-np.sqrt(w@before/len(a))
    lo,hi=np.quantile(v,[.025,.975],axis=0)
    return np.column_stack([x,y,y-x,lo,hi,(after<before).sum(0),(after>before).sum(0)])


def summarize(root):
    frozen=load(root/'冻结.json')
    require(sha(root/'设计.json')==frozen['config'] and version()==load(root/'设计.json')['code'],'version')
    require(sha(root/'开发/轨迹.csv')==frozen['source'] and sha(root/'开发/搜索.csv')==frozen['search'],'freeze')
    choice=frozen['selected']
    alternate=frozen['diagnostic']
    modes=[MODES.index(n) for n in dict.fromkeys((choice,alternate)) if n!='sr9']
    summary=[];axes=[];segment=[];confidence=[];windows=[];factors=[]
    for stage,expected in [('开发',TRAIN),('复验',REVIEW)]:
        cases=values(root/stage)
        require(tuple(cases)==expected,'groups')
        scores=[]
        for n,arr in cases.items():
            channels=list(arr[0][1]['joint_names'])+GYRO
            e=np.concatenate([v for _,_,v in arr])
            m=agg(e)
            scores.append(m/m[:1])
            w=block_weights([len(v) for _,_,v in arr])
            for k,key in enumerate(MODES):
                for j in range(10):
                    err=e[:,k,j]
                    r=dict(stage=stage,source=n,mode=key,ms=(j+1)*20,n=len(e))
                    summary.append(dict(**r,**metrics(err)))
                    for col,v,limit in zip(channels,rm(err,0),LIMIT,strict=True):
                        axes.append(dict(**r,axis=col,rmse=v,limit=limit,passed=int(v<=limit)))
                    if j in (4,9) and k in modes:
                        changes=differences(e[:,0,j],err,w)
                        for axis,z in zip([*channels,'leg','wheel','gyro'],changes,strict=True):
                            confidence.append(dict(**r,axis=axis,sr9=z[0],proposal=z[1],delta=z[2],
                                p025=z[3],p975=z[4],wins=int(z[5]),losses=int(z[6])))
            for seg,d,x in arr:
                for k,key in enumerate(MODES):
                    loc=dict(stage=stage,source=n,segment=seg,mode=key)
                    seed=d['initial'][:,k]
                    normals=d['load0'][:,k,1:]
                    for j in (4,9):
                        segment.append(dict(**loc,ms=(j+1)*20,n=len(x),**metrics(x[:,k,j])))
                    factors.append(dict(**loc,n=len(x),vxy_rms=rm(np.linalg.norm(seed[:,:2],axis=1)),vz_rms=rm(seed[:,2]),
                            mean_dz_mm=1000*seed[:,3].mean(),min_dz_mm=1000*seed[:,3].min(),max_dz_mm=1000*seed[:,3].max(),
                            no_support=int(np.sum(normals.sum(1)<1.)),median_n=np.median(normals.sum(1)),
                            p95_n=np.percentile(normals.sum(1),95),warm120_clips=int(np.sum(
                                (d['diagnostic'][:,4]<-.008)|(d['diagnostic'][:,4]>.010)))))
                    for i,at in enumerate(d['cut']):
                        s=d['initial'][i,k];f=normals[i]
                        row=dict(**loc,start_ns=at,state_ns=d['last'][i,0],mit_ns=d['last'][i,1],
                           imu_ns=d['last'][i,2],cmd_ns=d['last'][i,3],quiet_ns=d['quiet'][i],yaw_cmd=d['request'][i,2],
                           vx=s[0],vy=s[1],vz=s[2],dz_mm=s[3]*1000,az=d['load0'][i,k,0],
                           FL_n=f[0],RL_n=f[1],FR_n=f[2],RR_n=f[3])
                        for j in (4,9):
                            ix=x[i,k,j]
                            for label,a in [('leg',P.LEGS),('wheel',P.WHEELS),('gyro',[16,17,18])]:
                                row[label+str((j+1)*20)]=rm(ix[a])
                        windows.append(row)
        res=np.stack(scores,axis=1)
        print(stage,'score',choice,float((res[MODES.index(choice)]@WEIGHTS).mean()),'diagnostic',alternate,
            float((res[MODES.index(alternate)]@WEIGHTS).mean()))
        for name,index in zip((choice,alternate),[MODES.index(choice),MODES.index(alternate)]):
            rr=res[index]
            print(stage,name,rr.mean(1).round(5).tolist(),flush=True)
        if stage=='开发':require(abs(float((res[MODES.index(choice)]@WEIGHTS).mean())-frozen['score'])<1.e-12,'score')
    tab={'分段.csv':summary,'分轴.csv':axes,'按方向.csv':segment,'配对区间.csv':confidence,'逐窗.csv':windows,'接触.csv':factors}
    for file,rows in tab.items():csv_out(root/file,rows)
    print('rows',[(k,len(t)) for k,t in tab.items()])
    write(root/'复算.json',dict(code=sha(Path(__file__)),review=sha(root/'复验/轨迹.csv'),selected=choice,
        diagnostic=alternate,seed=601222,block=5,reps=2000,counts={k:len(v) for k,v in tab.items()}))


if __name__=='__main__':summarize(Path(sys.argv[1]))
