"""Orthographic EGL depth from the sealed camera setup. Labels follow prediction."""
from hashlib import sha256

import numpy as np
import mujoco as mj
from .camera_scene import Projection,need,samples,arrival,PAINT
from .depth import world,HeightObserver
from .camera import Observer,MaskObserver
from s2r_crossing.vision_scene import layout

TILT=np.deg2rad(2.25)
GRADE=np.tan(TILT)


class DepthProjection(Projection):
    def __init__(self,site):
        super().__init__(site)
        self.m.geom('target').rgba[:]=[float(i) for i in PAINT.split()]
        _,center,fwd,cross=layout(site)
        self.grade=GRADE*fwd[0],GRADE*cross[0]
        self.center[2]=(16.4-center[0])*GRADE
        self.m.cam_pos[:,2]+=self.center[2]
        floor=self.m.geom('floor')
        floor.pos[:]=[16.4,0,0]
        floor.quat[:]=[np.cos(TILT/2),0,np.sin(TILT/2),0]
        self.m.geom_sameframe[0]=0
        self.d=mj.MjData(self.m)
        self.raw=np.empty((96,160),np.float32)
        self.input=sha256()
        self.rgb=sha256()

    def snapshot(self,deg,q,x,height,hidden=False):
        if q is not None:self.d.qpos[:]=q
        self.m.geom('target').size[1]=height/2
        self.d.mocap_pos[0]=(0,0,-3) if x is None else self.center+x*self.axis+(0.,0.,height/2-self.grade[1]*x)
        mj.mj_forward(self.m,self.d)
        rr=self.render
        rr.update_scene(self.d,camera='view'+str(deg),scene_option=self.hide if hidden else self.show)
        frame=rr.render()
        self.last_rgb=frame
        self.rgb.update(frame.tobytes())
        np.testing.assert_allclose(self.d.geom_xmat[0][2::3],[np.sin(TILT),0,np.cos(TILT)],atol=1e-12) if hidden else None
        # MuJoCo 3.3.7 Renderer depth mode inverts a *perspective* matrix.
        # Read the same EGL framebuffer directly and undo its linear reversed Z.
        camera=rr.scene.camera[0]
        need(camera.orthographic and rr._mjr_context is not None,'orthographic EGL required')
        mj.mjr_readPixels(None,self.raw,rr._rect,rr._mjr_context)
        near,far=camera.frustum_near,camera.frustum_far
        depth=near+(1-self.raw[::-1])*(far-near)
        self.input.update(depth.tobytes())
        return depth

    def calibrate(self,deg,height):
        ref=self.snapshot(deg,None,None,height,True)
        plane,forward=world(ref,deg)
        plane=plane+forward*self.grade[0]+self.grade[1]*(np.arange(160)-79.5)/32
        obj=self.snapshot(deg,None,0,height,True)
        z,f=world(obj,deg)
        floor_error=float(abs(plane[45:51,77:83]).max())
        top_error=float(abs(z[:,79:81].max()-height))
        offset=float(abs(f[:,79:81][z[:,79:81]>height-.001]).max())
        need(floor_error<.001 and top_error<.001 and offset<=.141,'depth calibration')
        return dict(deg=deg,height_m=height,floor_error_m=floor_error,top_error_m=top_error,max_offset_m=offset)

    def run(self,r,c,deg,height):
        self.input=sha256()
        self.rgb=sha256()
        ref=self.snapshot(deg,None,None,height,True)
        det=HeightObserver(ref,deg,self.grade)
        old=Observer(self.last_rgb)
        mask=MaskObserver(self.last_rgb)
        rows=[]
        for t,q,x in samples(r,c,self.m,self.order):
            depth=self.snapshot(deg,q,x,height)
            vote=det.sample(t,depth),old.sample(t,self.last_rgb),mask.sample(t,self.last_rgb)
            body,visible,alone=self.labels(deg,x)
            rows.append((t,arrival(t),body,visible,alone,x is not None,*vote))
        return rows,self.rgb.hexdigest(),self.input.hexdigest()
