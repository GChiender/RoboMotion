"""Independent dual and per-contact checks plus target-clock sensitivity."""
from pathlib import Path
import csv,sys,hashlib,json
import numpy as np
from scipy.optimize import linprog
from . import contact_force as f,contact_bounds as b

def read(path):
    with path.open(encoding='utf-8-sig')as g:return list(csv.DictReader(g))
def write(path,rows):
    with path.open('x',encoding='utf-8-sig',newline='')as g:
        w=csv.DictWriter(g,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def norm(a):return np.max(np.abs(a))
def check(wire,sec,reference,e,j,rows,proof):
    ii=wire[:,0]*.0005<sec
    wire=wire[ii]
    dt=np.minimum(.0005,sec-wire[:,0]*.0005)
    F=wire[:,11:14]*dt[:,None]
    up=wire[0,14:17]
    axle=wire[:,8:11];r=wire[:,5:8];arm=wire[:,2:5]
    # Directly derive the permitted change from the wheel spin axis.
    a=np.cross(axle,r)
    lateral=np.c_[-a[:,1],a[:,0],np.zeros(len(a))]
    lateral/=np.linalg.norm(lateral,axis=1)[:,None]
    pivot=np.einsum('ij,ij->i',F,lateral)
    radius=np.sqrt(np.maximum(pivot**2+(.7*F[:,2])**2-np.sum(F[:,:2]**2,axis=1),0.))
    lo=np.minimum(-radius-pivot,0.)
    hi=np.maximum(radius-pivot,0.)
    A=lateral[:,:2].T
    mom=np.cross(arm,lateral)
    y=mom@up
    base=np.cross(arm,F).sum(0)@up
    origin=np.cross(r,F)
    u=np.array([up[2],0.,-up[0]]);u/=np.linalg.norm(u)
    B=np.vstack([A,mom@u,mom@np.cross(up,u)])
    for k,M in [('linear',A),('tilt',B)]:
        row,=[x for x in rows if x['mode']==k]
        for side,coef in [('lo',-1),('hi',1)]:
            name=f'{e}_{j}_{k}_{side}'
            x=proof[name]
            dual=proof[name+'_dual']
            g=y*coef+M.T@dual
            dual_max=np.maximum(g*lo,g*hi).sum()
            trial=F+x[:,None]*lateral
            obj=np.cross(arm,trial).sum(0)@up
            err=max(abs(obj-float(row[side])),abs(dual_max-coef*(obj-base)),norm(M@x),
                    norm(np.sum(axle*(np.cross(r,trial)-origin),axis=1)),
                    np.max(np.linalg.norm(trial[:,:2],axis=1)-.7*F[:,2]))
            if err>2.e-7:raise ValueError(('verification failed',e,j,side,k,err))
    # Minimum L-infinity change in integrated horizontal force to attain this yaw.
    C=np.vstack([A,-A]);n=len(y)
    cost=np.r_[np.zeros(n),1.]
    sol=linprog(cost,A_ub=np.c_[C,-np.ones(4)],b_ub=np.zeros(4),A_eq=[np.r_[y,0.]],b_eq=[reference-base],
                bounds=[*zip(lo,hi),(0.,None)],method='highs-ds',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
    if not sol.success:raise ValueError(sol.message)
    x=sol.x[:-1]
    net=A@x
    # λ ω - μ C is free of the shared epigraph variable for nonnegative μ of sum<=1.
    lam=sol.eqlin.marginals[0];mu=-sol.ineqlin.marginals
    c=C.T@mu-y*lam
    lower=lam*(reference-base)+np.minimum(c*lo,c*hi).sum()
    if max(abs(norm(net)-sol.fun),abs(y@x+base-reference),abs(lower-sol.fun),-mu.min(),sum(mu)-1,
           max(x-hi),max(lo-x))>2e-7:raise ValueError('minimum impulse certificate')
    return dict(event=e,ms=5*j,min_delta_Ns=sol.fun,dx=net[0],dy=net[1],dual_bound=lower)

def main(folder):
    rows=read(folder/'约束.csv')
    clock=read(folder/'时钟.csv')
    tilt=read(folder/'姿态扰动.csv')
    net=[];counter=[];memo={}
    assert len(tilt)==68 and len(rows)==32 and len(clock)==120
    with np.load(folder/'证书.npz')as proof:
        for e in range(1,5):
            with np.load(folder/f'C{e}.npz')as z:
                data={k:z[k]for k in ('wire','0_loads','ti','0_measH')}
                for j in (4,12):
                    subset=[r for r in rows if int(r['event'])==e and round(float(r['ms']))==5*j]
                    assert len(subset)==4
                    ref=float(subset[0]['observed'])
                    net.append(check(data['wire'],float(subset[0]['ms'])*.001,ref,e,j,subset,proof))
                    for v in clock:
                        if int(v['event'])!=e or int(v['ms'])!=j*5:continue
                        dt=int(v['duration_ns'])
                        key=(e,j,dt)
                        if key not in memo:
                            x={**data,'ti':data['ti'].copy()}
                            x['ti'][j]=x['ti'][0]+dt
                            memo[key]=list(b.score(x,e,j,{}))[2]
                        alt=memo[key];q=float(v['reference'])
                        if int(v['shift_imu_frames'])==0 and float(v['query_joint_ms'])==0:
                            assert abs(ref-q)<1e-10
                        counter.append({**v,'lo':alt['lo'],'hi':alt['hi'],'missing':max(0.,alt['lo']-q,q-alt['hi'])})
    write(folder/'最小线冲量.csv',net)
    write(folder/'时钟复核.csv',counter)
    summary=[]
    for e in range(1,5):
        q=[x for x in tilt if int(x['event'])==e]
        assert len(q)==len(f.grid()) and [int(x['idx'])for x in q]==list(range(17))
        for j in (20,60):
            values=[x for x in counter if int(x['event'])==e and int(x['ms'])==j]
            nominal=[x for x in values if not int(x['shift_imu_frames'])]
            lower=min(x['missing']for x in nominal)
            all_low=min(x['missing']for x in values)
            summary.append(dict(event=e,ms=j,min_joint=lower,min_imu_joint=all_low,
                                still_missing=sum(x['missing']>1.e-6 for x in values),max_imu_joint=max(x['missing'] for x in values),
                                tilt_small=min(float(x['gap'+str(j)])for x in q[:9]),tilt_all=min(float(x['gap'+str(j)])for x in q),
                                min_axle_rmse=max(0.,min(float(x['max_wheel'])for x in q))))
            print(summary[-1])
    write(folder/'汇总.csv',summary)
    print('Min linear impulse',net)
    score=[]
    for idx in range(17):
        z=[x for x in tilt if int(x['idx'])==idx]
        base=[x for x in tilt if int(x['idx'])==0]
        assert [x['event'] for x in z]==['1','2','3','4']
        item=dict(idx=idx,roll=z[0]['roll_delta'],pitch=z[0]['pitch_delta'])
        for k in ('gap20','gap60','wz','gyro','leg','wheel','max_wheel'):
            for label,group in [('L',(0,2)),('R',(1,3))]:
                item[k+'_'+label]=sum(float(z[i][k])<=float(base[i][k])for i in group)
        score.append(item)
    write(folder/'一致性.csv',score)
    print('Two left non-worsening',[(x['idx'],x['gap20_L'],x['gap60_L']) for x in score if x['gap20_L']==2])
    files=[*Path(__file__).parent.glob('contact*.py'),Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_arrival/contact/extra.md']
    with (folder/'复核摘要.json').open('x')as out:json.dump({v.name:hashlib.sha256(v.read_bytes()).hexdigest() for v in sorted(files)},out,indent=2)
if __name__=='__main__':main(Path(sys.argv[1]))
