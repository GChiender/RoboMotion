"""Same-session repeatability, aligned by the first rising MIT stiffness edge."""
import itertools,json,hashlib,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/"Tools/p30w_motion"))
from dynamics_score import quaternion_at

out=Path(sys.argv[1]).resolve()
inputs=out.parent/"输入"
info=json.loads((inputs/"A.json").read_bytes())
if hashlib.sha256((inputs/"A.npz").read_bytes()).hexdigest()!=info["native_sha256"]:
    raise ValueError("changed recording A")
with np.load(inputs/"A.npz") as data:
    w=dict(data)
feet=np.array([n.endswith("_foot_joint") for n in w["joint_names"]])
kp=w["raw_target"][:,~feet,3]
idx=np.flatnonzero((kp[:-1]==0).all(axis=1)&(kp[1:]==500).all(axis=1))+1
assert w["raw_target_send_ns"][idx].tolist()==info["anchors"]
stand=np.isclose(w["raw_target"][:,~feet,0],np.tile([0,.8,-1.5],4),rtol=0.,atol=1e-10).all(axis=1)
runs=[]
for i in idx:
    j=np.flatnonzero(stand[i:])[0]+i
    k=np.flatnonzero(~stand[j:])[0]+j
    runs.append([(int(w["raw_target_send_ns"][x])-int(w["raw_target_send_ns"][i]))/1e9 for x in [j,k]])
report=dict(input_sha=info["native_sha256"],stand_target_s=runs,windows={})
for seconds in (6,9):
    samples=[]
    for n,anchor in enumerate(info["anchors"],1):
        evidence=json.loads((out.parent/"冻结复验"/f"A-{n}-{seconds}s.json").read_bytes())
        if (evidence["input_sha256"]!=info["native_sha256"] or not evidence["models"] or
            evidence["audit"]["anchor_ns"]!=anchor):
            raise ValueError("wrong baseline")
        jt,ut=w["send_ns"]-anchor,w["raw_imu_send_ns"]-anchor
        jgrid=np.arange(0,seconds*10**9+1,2_000_000)
        ugrid=np.arange(0,seconds*10**9+1,5_000_000)
        def sample(t,v,grid):
            if t[0]>grid[0] or t[-1]<grid[-1]:
                raise ValueError("extrapolation")
            return np.column_stack([np.interp(grid,t,a) for a in v.T])
        imu=w["raw_imu"]
        q=imu[:,6:10]/np.linalg.norm(imu[:,6:10],axis=1,keepdims=True)
        quat=quaternion_at(ut,q,ugrid)
        tilt=np.degrees(np.arccos(np.clip(1-2*(quat[:,:2]**2).sum(axis=1),-1.,1.)))[:,None]
        samples.append(dict(leg_q_rad=sample(jt,w["q"][:,~feet],jgrid),
             wheel_dq_rad_s=sample(jt,w["dq"][:,feet],jgrid),
             gyro_rad_s=sample(ut,imu[:,3:6],ugrid),tilt_deg=tilt))
    result=report["windows"][seconds]={}
    for field in samples[0]:
        pairs=np.array([np.mean((a[field]-b[field])**2,axis=0) for a,b in itertools.combinations(samples,2)])
        result[field]=dict(pooled_rmse=float(np.sqrt(pairs.mean())),pair_rmse=np.sqrt(pairs.mean(axis=1)).tolist(),
                  worst_pair_axis_rmse=float(np.sqrt(pairs.max())),pairs_12_13_23=np.sqrt(pairs).tolist())
    print(seconds, {k:(round(v['pooled_rmse'],6),round(v['worst_pair_axis_rmse'],6)) for k,v in result.items()})
print(runs)
(out/"起身重复性.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
