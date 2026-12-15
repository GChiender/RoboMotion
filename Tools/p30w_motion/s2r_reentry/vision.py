"""DW orthographic depth, extended side approach. Offline simulation only."""
from collections import deque
from hashlib import sha256
import math
import xml.etree.ElementTree as ET

import mujoco as mj
import numpy as np
from patrol30.body import install
from s2r_crossing.vision_scene import position as legacy,vec
from s2r_clearview.camera_scene import need,MODEL,PAINT
from s2r_clearview.depth_scene import DepthProjection,TILT,GRADE
from s2r_clearview.depth import ROW,DIST,WIDTH,SCALE
from s2r_clearview.low_follow import Follow

COL=(np.arange(256,dtype=np.float32)-127.5)/SCALE
CENTER=slice(48,208)
OUTER=1.90

def position(side,elapsed_ms,extended=True):
    """Elapsed time from the scheduled first crossing edge; geometry owned by caller."""
    need(side in (-1,1),'direction')
    if extended and -3648<=elapsed_ms<-1648:
        return side*(-3.+.000625*(elapsed_ms+3648))
    return legacy('medium',side,elapsed_ms+1648)

def checked(depth):
    need(isinstance(depth,np.ndarray) and depth.dtype.kind=='f' and depth.shape==(96,256)
         and np.isfinite(depth).all() and depth.min()>0,'invalid wide depth')

class WideEye:
    """Only accepts a static reference, calibration, time and current depth."""
    def __init__(self,reference,view,grade):
        checked(reference)
        self.inner=Follow(reference[:,CENTER],view,grade)
        self.limit=reference-DIST
        self.c=math.cos(math.radians(view))
        self.s=math.sin(math.radians(view))
        self.af,self.ax=grade
        self.track=deque(maxlen=4)
        self.last=None

    def sample(self,t,depth):
        checked(depth)
        near=self.inner.sample(t,depth[:,CENTER])['follow20']
        if self.last is None or t-self.last!=50:
            self.track.clear()
        self.last=t
        r=6-depth
        f=self.c*ROW-self.s*r
        h=self.c*r+self.s*ROW+self.af*f+self.ax*COL
        mask=(h>.20)&(abs(f)<WIDTH)&(depth<=self.limit)&(abs(COL)>=OUTER)
        vote=0
        bad=False
        if mask.any():
            y,x=np.nonzero(mask)
            projected=np.floor(48+SCALE*f[y,x]).astype(int)*256+x
            cols=np.unique(projected)%256
            bad=len(cols)>=18 and (len(cols)>185 or cols.max()-cols.min()>14)
            if len(cols)<18 or bad:
                self.track.clear()
            else:
                self.track.append(float(cols.mean()-127.5))
                a=list(self.track)
                vote=int(len(a)==4 and abs(a[0])-abs(a[-1])>=1.5
                         and all(abs(u-v)<=4 for u,v in zip(a,a[1:])))
        else:
            self.track.clear()
        failed=bad or near['quality']!='ok'
        return dict(warning=int(not failed and (near['warning'] or vote)),
             quality='uncertain' if failed else 'ok',inner=int(near['warning']),outer=vote,
             inner_quality=near['quality'],outer_quality='uncertain' if bad else 'ok',
             armed=near['armed'])

class Wide(DepthProjection):
    def __init__(self,site,scene,view,height,forward):
        need(view in (0,50) and np.isfinite(height) and height>0,'camera')
        fx,fy=forward
        need(abs(math.hypot(fx,fy)-1.)<1.e-6,'unit forward')
        self.site=site
        self.view=view
        self.height=height
        self.axis=np.array([-fy,fx,0.])
        fwd=np.array([fx,fy,0.])
        self.center=np.array([*scene['start'],0.])+1.4*fwd
        x0=scene['size'][0]
        self.center[2]=(x0-self.center[0])*GRADE
        self.grade=(GRADE*fx,-GRADE*fy)
        w,xml=install(scene)
        need(w.robot.sources['urdf_sha256']==MODEL,'asset')
        root=ET.fromstring(xml)
        world=root.find('worldbody')
        for e in world.findall('light'):world.remove(e)
        for e in root.findall('.//site'):e.set('rgba','0 0 0 0')
        floor=world.find("geom[@name='floor']")
        floor.set('pos',vec([x0,0,0]))
        floor.set('quat',vec([math.cos(TILT/2),0,math.sin(TILT/2),0]))
        for e in world.find("body[@name='base_link']").iter('geom'):
            e.set('rgba',PAINT)
            e.set('group','1')
        visual=ET.SubElement(root,'visual')
        ET.SubElement(visual,'global',offwidth='256',offheight='96')
        ET.SubElement(visual,'quality',offsamples='0')
        ET.SubElement(visual,'headlight',ambient='1 1 1',diffuse='0 0 0',specular='0 0 0')
        angle=math.radians(view)
        vertical=np.array([0.,0.,1.])
        normal=math.cos(angle)*vertical-math.sin(angle)*fwd
        up=-math.cos(angle)*fwd-math.sin(angle)*vertical
        ET.SubElement(world,'camera',name='view'+str(view),pos=vec(self.center+6*normal),
            xyaxes=vec([*self.axis,*up]),orthographic='true',fovy='3')
        actor=ET.SubElement(world,'body',name='actor',mocap='true',pos='0 0 -3')
        ET.SubElement(actor,'geom',name='target',type='cylinder',size=vec([.14,height/2]),rgba=PAINT)
        raw=ET.tostring(root,encoding='unicode')
        self.digest=sha256(raw.encode()).hexdigest()
        self.m=mj.MjModel.from_xml_string(raw)
        self.order=tuple(map(int,w.qi))
        need(self.m.nq==23 and np.count_nonzero(self.m.geom_group==1)==35,'geometry')
        self.d=mj.MjData(self.m)
        self.show=mj.MjvOption()
        self.hide=mj.MjvOption()
        self.hide.geomgroup[1]=0
        self.marks=self.m.geom_group==1
        self.target=self.m.geom('target').id
        self.raw=np.empty((96,256),np.float32)
        self.input=sha256()
        self.rgb=sha256()
        self.render=mj.Renderer(self.m,height=96,width=256)
        self.reference=self.frame(view,None,None,True)
        self.eye=WideEye(self.reference,view,self.grade)

    def frame(self,view,q,x,hidden=False):
        need(view==self.view,'wrong camera')
        return self.snapshot(view,q,x,self.height,hidden)

    def sample(self,t,depth):
        return self.eye.sample(t,depth)
