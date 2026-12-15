"""Independent joint-only calculation on already inspected development sessions A and C."""
import sys
from pathlib import Path
import numpy as np
from replay_cycles import dyn, MS, NS, sha, read, write
from study import observe, LEG


def centers(q):
    # Closed form for the P30W C0 HW0D3 URDF pinned in main(), in base_link.
    hip,thigh,calf=q[:,0::4],q[:,1::4],q[:,2::4]
    x=np.array([.3015,-.3015,.3015,-.3015])-.32*(np.sin(thigh)+np.sin(thigh+calf))
    side=np.array([1.,1.,-1.,-1.])
    drop=.32*(np.cos(thigh)+np.cos(thigh+calf))
    y=side*(.067+.21279*np.cos(hip))+drop*np.sin(hip)
    z=side*.21279*np.sin(hip)-drop*np.cos(hip)
    return np.stack([x,y,z],axis=-1)


def residual(q):
    points=centers(q)
    offset=points-points.mean(axis=1,keepdims=True)
    cov=offset.transpose(0,2,1)@offset/4
    eigen,normal=np.linalg.eigh(cov)
    return np.sqrt(np.maximum(eigen[:,0],0))*1000


def describe(w,left,right):
    sel=(w['send_ns']>=left)&(w['send_ns']<right)
    cmd=(w['raw_target_send_ns']>=left)&(w['raw_target_send_ns']<right)
    v=residual(w['q'][sel])
    return dict(start_ns=left,stop_exclusive_ns=right,samples=int(len(v)),
                median_mm=float(np.median(v)),p05_p95_mm=np.percentile(v,[5,95]).tolist(),
                median_target_mm=float(np.median(residual(w['raw_target'][cmd,:,0]))),
                median_q_rad=np.median(w['q'][sel][:,LEG],axis=0).tolist(),
                peak_leg_speed_rad_s=float(abs(w['dq'][sel][:,LEG]).max()))


def main(source,out):
    runs=read(out/'cycles.json')
    a=runs['input']
    model_hash='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
    if sha(Path(a['urdf']))!=model_hash or a['urdf_sha256']!=model_hash:
        raise ValueError("model dimensions changed")
    records={}
    for path in [source/'输入/A.json',*sorted((source/'输入').glob('原地*60度_*.json'))]:
        info=read(path)
        npz=path.with_suffix('.npz')
        if info['urdf_sha256']!=model_hash or sha(npz)!=info['native_sha256']:
            raise ValueError("changed input")
        with np.load(npz,allow_pickle=False) as f:
            w=dict(f)
        if not np.array_equal(w['joint_names'],dyn.JOINTS):
            raise ValueError("unexpected joint order")
        row=records[path.stem]=dict(input_sha256=sha(npz),capture_id=info['capture_id'])
        if path.stem=='A':
            if a!=info:
                raise ValueError("recording mismatch")
            for key,r in runs['results'].items():
                if not r['models']:
                    continue
                b=r['phase_board_ns']
                row[key]=describe(w,b[1],b[2])
                for name,m in r['models'].items():
                    with np.load(out/m['curve']) as v,np.load(out/f'{key}-{name}-geometry.npz') as g:
                        for trace in ('real','sim'):
                            q=v[trace+'_geometry_q'][v[trace+'_geometry_valid']]
                            np.testing.assert_allclose(residual(q),g[trace+'_plane_rms_mm'],atol=2e-5,rtol=0)
        else:
            anchor=info['anchors'][0]
            old=read(source/'冻结复验'/path.name)
            checks,inputs=observe(w,info,anchor,0)
            if (not old['models'] or old['input_sha256']!=sha(npz) or inputs is None
                    or checks['t0_ns']>anchor-500*MS or info['capture_id']==a['capture_id']):
                raise ValueError("ineligible turn")
            tail=info['tail']['window']
            row.update(status=info['trial']['execution_status'],
                       pre=describe(w,anchor-500*MS,anchor),
                       tail=describe(w,tail['start_board_ns'],tail['end_board_ns']+1))
    write(out/'wheel_check.json',dict(code=sha(Path(__file__)),urdf_sha256=model_hash,records=records))
    for name,row in records.items():
        print(name,[(k,round(v['median_mm'],3),round(v['median_target_mm'],3),round(v['peak_leg_speed_rad_s'],3))
                    for k,v in row.items() if isinstance(v,dict)])


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
