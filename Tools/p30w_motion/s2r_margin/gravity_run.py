"""Replay the four frozen guards and branches, then assess observed momentum in a separate pass."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_contactfit import settle as s,brake as b
from . import gravity as g,gravity_solver as f

WORK=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_margin/gravity'
FIXED='f8006706a20cd9452aff713186dc807a5f1c3107ca9822ad10d3b3bee98c8c44'
SOURCE='3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc'
REFS=('d62ff11229cabd84930e1390307a946cf297b4e2a97b703dc06037abbdb0f637',
      'f4b5251b49291846331664a2cde7c3b408f0ac2be5fb30f20c17f67f028ed2c5')
REPLAY=('frozen','spin_frozen','free_frozen')


def observed(m,w,S,B,time,r,tj,joints):
    scratch=b.mj.MjData(m)
    v=g.sample(tj,joints.reshape(len(tj),-1),time).reshape(len(time),16,2)
    rows=[]
    for imu,state in zip(r,v,strict=True):
        q=imu[[9,6,7,8]];q/=np.linalg.norm(q)
        scratch.qpos[3:7],scratch.qvel[3:6]=g.mo(q,imu[3:6],B,S,False)
        scratch.qpos[w.qi]=state[:,0]
        scratch.qvel[w.vi]=state[:,1]
        b.mj.mj_fwdPosition(m,scratch)
        rows.append(g.momentum(m,scratch,S[2]))
    return np.array(rows)


def run(args):
    inputs,folder,out,e=args
    batch='D1' if e<=2 else 'D2'
    key='e%d_'%e
    branch=folder/'收尾对齐01/分支'/(batch+'.npz')
    calib=folder/'坡度辨识01/冻结.json'
    s.require(s.m.sha(branch)==REFS[0 if e<=2 else 1] and s.m.sha(calib)==FIXED,'input digest')
    par=json.loads(calib.read_text())['estimate']['full']
    with np.load(branch)as z:z=dict(z)
    t=z[key+'time'];at=int(t[0]);n=40*(len(t)-1)
    raw,*_=s.p.read(inputs,batch)
    names=list(z['axis_names'])
    order=np.array([list(raw['joint_names']).index(k) for k in names])
    h=b.prefix(raw,at)
    eng=s.world()
    j=raw['target_board_ns'].searchsorted(at)
    s.require(j in b.triggers(raw['target_board_ns'],raw['target']) and raw['target_board_ns'][j]==at,'trigger')
    save={'t':t,'axis':names,'par':par}
    for k,x in h.items():save['prefix_'+k]=x
    rows=[]
    for mode in (*f.MODES,*REPLAY):
        replay=mode in REPLAY
        arm=('plane_normal','plane_spin','plane_free')[REPLAY.index(mode)] if replay else mode
        tape=save['plane_normal_tape'] if replay else None
        val,meta,clip=f.forecast(eng,h,at,order,names,400 if replay else n,par,arm,tape)
        if mode=='base':
            for k,k2 in [('coarse',''),('contacts','_contacts'),('commands','_mit')]:
                np.testing.assert_array_equal(val[k],z[key+'predict'+k2])
        if mode=='frozen':
            for k,v in val.items():np.testing.assert_array_equal(v,save['plane_normal_'+k][:len(v)])
        if replay:np.testing.assert_array_equal(val['tape'],tape)
        for k,v in val.items():save[mode+'_'+k]=v
        rows.append(dict(batch=batch,event=e,mode=mode,at=at,**meta,**s.hazard(val['coarse'],clip)))
    # Only now retrieve the evaluation traces.
    st,imu,_=s.truth(raw,t,order)
    np.testing.assert_array_equal(st,z[key+'truth'])
    np.testing.assert_array_equal(imu,z[key+'imu'])
    save.update(st=st,imu=imu)
    for label in ('imu','state'):
        clock=raw[label+'_board_ns']
        a,bx=clock.searchsorted([at,at+200*s.MS],'right')
        part=slice(a-2,bx+1)
        save[label+'_ns']=clock[part]
        q=raw[label][part]
        if label=='state':q=q[:,order]
        save[label+'_raw']=q
        diff=np.diff(clock[part])
        s.require(diff.min()>0 and diff.max()<=(10 if label=='imu' else 4)*s.MS,'health')
    B=g.rotate(par[:2]);S=g.rotate(par[4:])
    it=save['imu_ns'][1:-1];q=save['imu_raw'][1:-1]
    save['measured_H']=observed(eng.world.model,eng.world,S,B,it,q,save['state_ns'],save['state_raw'][:,:,:2])
    save['raw_H']=observed(eng.world.model,eng.world,np.eye(3),np.eye(3),it,q,save['state_ns'],save['state_raw'][:,:,:2])
    with (out/('E%d.npz'%e)).open('xb') as stream:np.savez_compressed(stream,**save)
    return rows


def main(inputs,folder,out):
    s.require(s.m.sha(inputs[1])==SOURCE,'raw identity')
    out.mkdir()
    with ProcessPoolExecutor(4)as pool:
        rows=sum(pool.map(run,[(inputs,folder,out,e)for e in range(1,5)]),[])
    s.csv_out(out/'初态.csv',rows)
    s.m.write(out/'输入.json',dict(inputs=[SOURCE,FIXED,*REFS],
        code={k.name:s.m.sha(k)for k in [Path(q.__file__)for q in (s,b,f,g)]+[Path(__file__),WORK/'plan.md',WORK/'extra.md']}))

if __name__=='__main__':
    main(tuple(map(Path,sys.argv[1:-2])),*map(Path,sys.argv[-2:]))
