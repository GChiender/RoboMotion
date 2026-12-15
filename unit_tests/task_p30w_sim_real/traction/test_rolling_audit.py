"""Closed-form and independent FK checks for SR12."""
import unittest
import numpy as np
import rolling_audit as audit


class TestRolling(unittest.TestCase):
    def test_k1_known_yaw_and_side_mismatch(self):
        p=np.array([[[.4,.3,-.5],[-.4,.3,-.5],[.4,-.3,-.5],[-.4,-.3,-.5]]])
        up=np.array([[0.,0.,1.]])
        axis=np.broadcast_to([0.,1.,0.],p.shape)
        gyro=.2*up
        wheel=np.zeros_like(p)
        wheel[:,:,0]=.3*p[:,:,1]
        leg=-np.cross(gyro[:,None],p)-wheel
        result=audit.resolve(up,gyro,p,axis,leg+[.3,-.1,.2],wheel)
        np.testing.assert_allclose(result['forward'],[[.3,-.1,0]],atol=1.e-12)
        np.testing.assert_allclose(result['lateral'],[[0,.2,0]],atol=1.e-12)
        np.testing.assert_allclose(result['tangent_residual'],0,atol=1.e-12)
        np.testing.assert_allclose(result['side_residual'],0,atol=1.e-12)
        leg[:,:,1]=0
        side=audit.resolve(up,gyro,p,axis,leg,wheel)
        np.testing.assert_allclose(side['side_residual'],.2*p[:,:,0],atol=1.e-12)
        np.testing.assert_allclose(side['lateral'],0,atol=1.e-12)

    def test_k2_nonzero_leg_and_cylinder_offset(self):
        mj=audit.dyn.mj
        m=audit.plant()[1].model
        d=mj.MjData(m)
        q=np.array([[.13,-.76,1.53,2.1]*4])
        dq=np.linspace(-.32,.7,16).reshape(1,-1)
        up=audit.unit(np.array([[.07,.12,1.]]))
        ids=[m.joint(n).id for n in audit.dyn.JOINTS]
        d.qpos[:7]=[0,0,0,1,0,0,0]
        d.qpos[m.jnt_qposadr[ids]]=q[0]
        mj.mj_fwdPosition(m,d)
        vel=m.jnt_dofadr[ids]
        jac=np.empty((3,m.nv))
        for edge in [False,True]:
            p,axis,leg,wheel=audit.geometry(m,q,dq,up,edge)
            for i,name in enumerate(audit.dyn.JOINTS[3::4]):
                geom=m.geom(name.replace('_joint','_0'))
                point=p[0,i]
                offset=point-d.geom_xpos[geom.id]
                a=d.geom_xmat[geom.id].reshape(3,3)[:,2]
                self.assertAlmostEqual(abs(a@offset),geom.size[1] if edge else 0.)
                self.assertAlmostEqual(np.linalg.norm(np.cross(a,offset)),geom.size[0])
                self.assertLess(offset@up[0],0.)
                self.assertAlmostEqual(abs(axis[0,i]@a),1.)
                mj.mj_jac(m,d,jac,None,point,int(geom.bodyid.item()))
                np.testing.assert_allclose(jac[:,vel]@dq[0],leg[0,i]+wheel[0,i],atol=1.e-11)
                np.testing.assert_allclose(jac[:,vel[3::4]]@dq[0,3::4],wheel[0,i],atol=1.e-11)

    def test_k2_singular_and_omit(self):
        p=np.zeros((1,4,3))
        axis=np.broadcast_to([0,1,0],p.shape)
        with self.assertRaises(ValueError):
            audit.resolve(np.array([[1.,0,0]]),p[:,0],p,axis,p,p)
        p[:,:,:2]=[[.4,.3],[-.4,.3],[.4,-.3],[-.4,-.3]]
        wheel=np.zeros_like(p)
        wheel[:,1,0]=1.
        fit=audit.resolve(np.array([[0.,0.,1.]]),p[:,0]*0,p,axis,p*0,wheel,[0,2,3])
        np.testing.assert_array_equal(fit['forward'],[[0,0,0]])

    def test_k3_boundary_interpolation(self):
        t=np.array([0,2,5,10],dtype=np.int64)*audit.MS
        self.assertAlmostEqual(audit.integrate(t,t/audit.MS,audit.MS,7*audit.MS),.024)
        for bad in [t[:-1],t[::-1],np.r_[t,21*audit.MS]]:
            with self.assertRaises(ValueError):
                audit.integrate(bad,bad/audit.MS,audit.MS,7*audit.MS)

    def test_k4_permutation_or_timestamp_drift(self):
        c={'ticks':np.array([0,2,4,6,8]),'warm':1,'end':6,'anchor':1,
           'order':np.arange(16)[::-1],'bounds':[0,1,2,5]}
        v={'tick_ns':np.array([1,3,5]),'command_names':np.array(audit.dyn.JOINTS)[::-1],
           'zero_ns':4}
        audit.check_schedule(c,v)
        for k in ['tick_ns','command_names']:
            with self.assertRaises(ValueError):
                audit.check_schedule(c,{**v,k:v[k][::-1]})

    def test_k4_signed_closure(self):
        t=np.arange(401,dtype=np.int64)*5*audit.MS
        sec=t*1.e-9
        yaw=-7*sec
        fit={'forward':np.tile(np.radians([-5.,-3.,1.]),(len(t),1)),
             'heading_rate':np.full(len(t),np.radians(-6.5))}
        row=audit.section(t,yaw,fit,500*audit.MS,1500*audit.MS,-1,tail=-10.6)
        for k,val in [('yaw',7.1),('wheel',5.),('leg',3.),('tilt',-1.),('mismatch',-.5),
                      ('fusion',.5),('tail_offset',.1)]:
            self.assertAlmostEqual(row[k],val)

    def test_k5_sloped_plane_vs_twist(self):
        p=np.array([[[.4,.3,-.5],[-.4,.3,-.5],[.4,-.3,-.5],[-.4,-.3,-.5]]])
        slope=p.copy()
        slope[:,:,2]+=.04*slope[:,:,0]
        twist=p.copy()
        twist[:,:,2]+=[.01,-.01,-.01,.01]
        np.testing.assert_allclose(audit.plane_rms(np.r_[slope,twist]),[0,.01],atol=1.e-11)

    def test_k5_euler_derivative_nonlevel(self):
        p=np.array([[[.4,.3,-.5],[-.4,.3,-.5],[.4,-.3,-.5],[-.4,-.3,-.5]]])
        axis=np.broadcast_to([0.,1.,0.],p.shape)
        up=audit.unit(np.array([[.16,-.09,1.]]))
        left=audit.unit(np.cross(up,[1.,0.,0.]))
        gyro=up*.25+left*.1+np.array([[.3,0,0]])
        fit=audit.resolve(up,gyro,p,axis,p*0,p*0)
        np.testing.assert_allclose(fit['heading_rate'],[.25],atol=1.e-12)
