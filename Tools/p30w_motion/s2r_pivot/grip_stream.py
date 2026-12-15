"""Replay the two frozen free runs; attach wheel geometry, reaction forces and slip evidence."""
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET
import numpy as np
import mujoco as mj

from s2r_coast.load_contact import wheel_ids,jac,points
from s2r_transfer.sessions import URDF
from s2r_prefix import chain,turns
from s2r_prefix.run import base,sha,require,MS,load as read_json,phase,inputs,install
from . import grip_math as g
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_pivot/grip'
SRC=HERE.parents[1]/'task_p30w_s2r_prefix/main/连续'
PIN='6ec66292b7a1ac3797eef4672d20d4fdfb294bcfd6131ad5293f5115f1148d0a'
URDF_DIGEST='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
LEGS=['FL','FR','RL','RR']

def verify_model(m,names):
    require(sha(URDF)==URDF_DIGEST and [k[:2] for k in names[-4:]]==LEGS,'model')
    tree=ET.parse(URDF)
    for k in names:
        joint=tree.find(f'joint[@name="{k}"]')
        body=m.joint(k).bodyid[0]
        pos=np.fromstring(joint.find('origin').get('xyz'),sep=' ')
        axis=np.fromstring(joint.find('axis').get('xyz'),sep=' ')
        np.testing.assert_allclose(pos,m.body_pos[body],atol=1e-12)
        np.testing.assert_allclose(axis,m.joint(k).axis,atol=1e-12)
    ids=wheel_ids(m,names)
    for leg,i in zip(LEGS,ids):
        col=tree.find(f'link[@name="{leg}_foot"]/collision')
        size=col.find('geometry/cylinder')
        dims=[float(size.get('radius')),float(size.get('length'))/2]
        np.testing.assert_allclose(dims,m.geom_size[i,:2],atol=1.e-12)
        np.testing.assert_allclose(np.fromstring(col.find('origin').get('xyz'),sep=' '),m.geom_pos[i],atol=1e-12)
        rot=np.zeros(9)
        mj.mju_quat2Mat(rot,m.geom_quat[i])
        np.testing.assert_allclose(abs(rot.reshape(3,3)[:,2]),[0.,1.,0.],atol=1.e-8)
    return ids

def patches(m,d,ids):
    ctr,edge=points(m,d,ids)
    return jac(m,d,ids,ctr)[:,:2],jac(m,d,ids,edge)[:,:2],np.ptp(edge[:,2])

def observed(raw,w,names,events):
    t=raw['send_ns']
    ids=verify_model(w.model,names)
    m=w.model
    order=[list(raw['joint_names']).index(n) for n in names]
    d=mj.MjData(m)
    for event,at in events.items():
        block=slice(t.searchsorted(at-400*MS)-1,t.searchsorted(at+400*MS)+1)
        stamps=t[block]
        gyro,q=g.imugrid(stamps,raw['raw_imu_send_ns'],raw['raw_imu'])
        vel=np.zeros((len(stamps),m.nv))
        vel[:,3:6]=gyro
        vel[:,w.vi]=raw['dq'][block][:,order]
        pos=raw['q'][block][:,order]
        d.qpos[:3]=[0.,0.,.56]
        values=[]
        for j in range(len(stamps)):
            d.qpos[3:7]=q[j,[3,0,1,2]]
            d.qpos[w.qi]=pos[j]
            mj.mj_fwdPosition(m,d)
            values.append(patches(m,d,ids))
        mid,edge,gap=map(np.asarray,zip(*values))
        yield event,dict(t=stamps,legs=pos[:,:12],vel=vel,axes=w.vi,q=q,edge=edge,mid=mid,gap=gap)

def contacts(m,d,ids,vel):
    load=np.zeros(4);ss=np.zeros(4)
    j=np.empty((3,m.nv))
    f=np.empty(6)
    mat=np.zeros((4,2,m.nv))
    for i,c in enumerate(d.contact):
        low,high=sorted(c.geom)
        if low!=0 or high not in ids or c.efc_address<0:continue
        wheel=ids[high]
        mj.mj_contactForce(m,d,i,f)
        mj.mj_jac(m,d,j,None,c.pos,m.geom_bodyid[high])
        force=f[0]
        require(force>=0,'negative normal')
        mat[wheel]+=j[:2]*force
        load[wheel]+=force
        ss[wheel]+=force*np.sum((j[:2]@vel)**2)
    mat/=np.where(load>0,load,1.)[:,None,None]
    return load,ss,mat

def rollout(args,p,events,name):
    ref=SRC/(name+'.npz')
    require(sha(SRC/'回执.json')==PIN and sha(ref)==read_json(SRC/'回执.json')['hashes'][name],'frozen rollout')
    original=phase.independent
    advance=mj.mj_step
    n=0
    ctx=[]
    active=np.full(40*len(args['t']),-1,dtype=int)
    output={key:[] for key in events}
    for i,(key,at) in enumerate(events.items()):
        j=(at-args['t'][0])//500000
        active[j-801:j+803]=i
    keys=list(events)
    def start(*values):
        r=original(*values)
        install(r,p,name)
        ids=verify_model(r.world.model,args['names'])
        ctx.append((r,ids,{int(g):i for i,g in enumerate(ids)}))
        return r
    def tap(m,d):
        nonlocal n
        if not ctx:return advance(m,d)
        k=active[n]
        if k<0:
            advance(m,d)
        else:
            vel=d.qvel.copy()
            quat=d.qpos[[4,5,6,3]]
            legs=d.qpos[ctx[0][0].world.qi[:12]]
            advance(m,d)
            r,ids,lookup=ctx[0]
            # Euler step leaves geometry, contact and force arrays at pre-step q; verified against native trace.
            ctr,edge,gap=patches(m,d,ids)
            loads,sq,J=contacts(m,d,lookup,vel)
            output[keys[k]].append((args['t'][0]+500000*n,legs,vel,quat,ctr,edge,gap,loads,sq,J))
        n+=1
    with patch.object(base,'HERE',HERE),patch.object(phase,'independent',start),patch.object(mj,'mj_step',tap):
        z=base.integrate(**args,slot=0,ordinal=0)
    (r,ids,lookup),=ctx
    require(n==40*len(z['t']),'step count')
    with np.load(ref) as f:
        for k in ('t','x','vxy','tick','mit','switch','loads_N','contact_sq_N_m2s2'):
            np.testing.assert_array_equal(z[k],f[k])
    for key,buf in output.items():
        t,legs,v,q,mid,edge,gap,load,ss,J=map(np.asarray,zip(*buf))
        i=np.flatnonzero((t-z['t'][0])%(20*MS)==0)
        j=z['t'].searchsorted(t[i])
        np.testing.assert_array_equal(load[i],z['loads_N'][j])
        np.testing.assert_allclose(ss[i],z['contact_sq_N_m2s2'][j],rtol=1.e-12,atol=1.e-14)
        yield key,dict(t=t,legs=legs,vel=v,axes=r.world.vi,q=q,mid=mid,edge=edge,gap=gap,weight=load,loss=ss,J=J)
