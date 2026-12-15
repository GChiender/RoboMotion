"""Post-hoc P30W support geometry and release readback checks. Offline only."""
from pathlib import Path
import sys
import numpy as np
from replay_cycles import read, dyn, support_model, sha, MS, NS, write


def center_plane(pos):
    """Orthogonal least-squares wheel center plane residual RMS in millimeters."""
    if pos.shape[1:]!=(4,3):
        raise ValueError("need four wheel centers")
    centered=pos-pos.mean(axis=1,keepdims=True)
    return np.linalg.svd(centered,compute_uv=False)[:,-1]*1000/np.sqrt(4)


def low_points(model, q, quat):
    # Express every non-world collision shape relative to the base origin.
    mj=dyn.mj
    ids=[model.joint(n).id for n in dyn.JOINTS]
    adr=model.jnt_qposadr[ids]
    d=mj.MjData(model)
    d.qpos[:3]=0.
    g=np.nonzero(model.geom_bodyid!=0)[0]
    kinds=model.geom_type[g]
    box=kinds==mj.mjtGeom.mjGEOM_BOX
    if not (box|(kinds==mj.mjtGeom.mjGEOM_CYLINDER)).all():
        raise ValueError("unexpected shape")
    sizes=model.geom_size[g]
    names=[model.geom(i).name for i in g]
    foot=np.array([n.endswith('_foot_0') for n in names])
    if [n for n in names if n.endswith('_foot_0')]!=[f"{leg}_foot_0" for leg in ('FL','RL','FR','RR')]:
        raise ValueError("wheel ordering changed")
    centers=np.empty((len(q),4,3))
    heights=np.empty((len(q),len(g)))
    for k,(joints,attitude) in enumerate(zip(q,quat)):
        d.qpos[adr]=joints
        d.qpos[3:7]=attitude[[3,0,1,2]]/np.linalg.norm(attitude)
        mj.mj_fwdPosition(model,d)
        centers[k]=d.geom_xpos[g[foot]]
        axis=d.geom_xmat[g,6:9]
        h=np.where(box,(np.abs(axis)*sizes).sum(axis=1),
                   sizes[:,0]*np.linalg.norm(axis[:,:2],axis=1)+sizes[:,1]*abs(axis[:,2]))
        heights[k]=d.geom_xpos[g,2]-h
        if k%100==0 and abs(-heights[k].min()-dyn.ground_height(model,d))>1e-10:
            raise ValueError("support geometry mismatch")
    belly=names.index('base_link_0')
    other=~foot
    other[belly]=False
    return 1000*heights[:,foot],1000*heights[:,belly],1000*heights[:,other].min(axis=1),center_plane(centers)


def geometry(v,robot,rel):
    arrays={}
    summary={}
    for key in ['real','sim']:
        valid=v[key+'_geometry_valid']
        t=v['imu_ns'][valid]
        wheels,belly,other,plane=low_points(robot.model,v[key+'_geometry_q'][valid],v[key+'_quat'][valid])
        diff=wheels-belly[:,None]
        arrays.update({key+'_ns':t,key+'_plane_rms_mm':plane,key+'_wheel_minus_belly_mm':diff,
                       key+'_other_minus_belly_mm':other-belly})
        # No contact inferred. Find a geometric sign reversal and report any recrossing.
        edges={}
        for p,start,end,direction in [('rise',rel[0],rel[1],-1),('sit',rel[2],rel[3],1)]:
            rows=(t>=start)&(t<end)
            x=direction*diff[rows]
            changes=[]
            for col in x.T:
                ix=np.flatnonzero((col[:-1]<0)&(col[1:]>=0))+1
                changes.append(((t[rows][ix]-start)/NS).tolist())
            edges[p]=changes
        plateau=(t>=rel[1])&(t<rel[2])
        summary[key]=dict(crossings_by_wheel_s=edges,
             hold_center_plane_rms_median_mm=float(np.median(plane[plateau])),
             hold_wheel_range_median_mm=float(np.median(np.ptp(wheels[plateau],axis=1))),
             hold_median_height_above_lowest_wheel_mm=np.median(wheels[plateau]-wheels[plateau].min(axis=1)[:,None],axis=0).tolist(),
             other_lower_than_wheels_and_belly_samples=int((other<np.minimum(wheels.min(axis=1),belly)).sum()))
    return arrays,summary


def release(w,at):
    t=w['send_ns']-at
    tx=w['raw_target_send_ns']-at
    k=t.searchsorted(0)
    j=tx.searchsorted(0)
    rows={}
    for idx,name in enumerate(dyn.JOINTS):
        if name.endswith('_foot_joint'):
            continue
        baseline=(t>=-30*MS)&(t<0)
        short=(t>=0)&(t<30*MS)
        prev=w['tau'][baseline,idx]
        mid=float(np.median(prev))
        step=float((w['q'][k-1,idx]-w['raw_target'][j-1,idx,0])*500.)
        row=dict(median_nm=mid,baseline_range_nm=float(np.ptp(prev)),baseline_scaled_mad_nm=float(1.4826*np.median(abs(prev-mid))),
                 predicted_kp_removal_nm=step,peak_abs_dq_30ms=float(abs(w['dq'][short,idx]).max()),
                 last_pre_q_rad=float(w['q'][k-1,idx]),
                 delta_q_at_100ms_rad=float(w['q'][t.searchsorted(100*MS)-1,idx]-w['q'][k-1,idx]))
        if name.endswith('_hip_joint'):
            # Descriptive readback, NOT a motor command acknowledgement.
            trace=(w['tau'][short,idx]-mid)*np.sign(step)
            over=trace>=.5*abs(step)
            ix=np.flatnonzero(over[:-2]&over[1:-1]&over[2:])
            if len(ix):
                first=k+ix[0]
                row['half_step_bracket_ms']=[max(0.,float(t[first-1]/MS)),float(t[first]/MS)]
        rows[name]=row
    return rows


def main(source,out):
    evidence=read(out/'cycles.json')
    src=source/'输入/A.npz'
    conf=source/'冻结复验/support_A1.json'
    if sha(src)!=evidence['input']['native_sha256'] or sha(conf)!=evidence['config_sha256']:
        raise ValueError("changed data")
    with np.load(src,allow_pickle=False) as f:
        w=dict(f)
    factory=dyn.load_model(evidence['input']['urdf'])
    robots=dict(factory=factory,support=support_model(factory,'support',read(conf)))
    diag={}
    for key,r in evidence['results'].items():
        if not r['models']:
            continue
        b=r['phase_board_ns']
        rel=np.asarray(b)-b[0]
        row=diag[key]=dict(release=release(w,b[3]),geometry={})
        for name,m in r['models'].items():
            if sha(out/m['curve'])!=m['sha256'] or dyn.model_fingerprint(robots[name])!=m['fingerprint']:
                raise ValueError("model or replay drift")
            with np.load(out/m['curve'],allow_pickle=False) as f:
                arrays,summary=geometry(dict(f),robots[name],rel)
            path=out/f'{key}-{name}-geometry.npz'
            np.savez_compressed(path,**arrays)
            row['geometry'][name]=dict(curve=path.name,sha256=sha(path),**summary)
    write(out/'diagnostics.json',dict(source_sha256=sha(out/'cycles.json'),code_sha256=sha(Path(__file__)),results=diag))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
