"""Replay SR9 geometry with actual base/16-axis state. Truth is evaluated after inference."""
import math,csv
import xml.etree.ElementTree as ET
from hashlib import sha256
import numpy as np
import mujoco as mj
from patrol30.body import install
from s2r_crossing.vision_scene import layout,vec,position
from s2r_crossing.context import HERE,load
from .camera import index,arrival,MaskObserver,Observer

TASK='7772f78e04e9c7ee916108d173aacd7651796a5791fa38299496117149b74851'
DESIGN='7028e81a8d9155177fca49b4d9ae1149f4872822de4a5298153d8bb8ee20c73c'
MODEL='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
KINDS=('avoid_clear','avoid_left','avoid_right')
SITES=tuple(f'U{i}' for i in range(801,833))
PAINT='.035 .76 .87 1'
def need(v,name):
    if not v:raise ValueError(name)

def sha(path):return sha256(path.read_bytes()).hexdigest()

def sources():
    task=HERE/'核验/任务.csv'
    design=HERE/'三维/设计.json'
    need(sha(task)==TASK and sha(design)==DESIGN,'source changed')
    cfg=load(design)['cases']['standard']['cfg']
    with task.open(encoding='utf-8-sig') as f:
        rows=[v for v in csv.DictReader(f) if v['batch']=='standard' and v['name']=='medium']
    tasks={}
    for r in rows:
        s,k=r['site'],r['kind']
        c=cfg['conditions'][k][s]
        need(c['reference']==c['at']+c['start'] and c['line_offset']==0,'onset')
        a=r['appearance_ms']
        need((a and int(a)==c['reference']) if c['target'] else not a,'mismatch')
        tasks[s,k]=(r,c)
    need(len(tasks)==len(rows)==96 and set(tasks)=={(s,k) for s in SITES for k in KINDS},'matrix')
    return [[tasks[s,k] for k in KINDS] for s in SITES]

def model(s):
    m,center,fwd,cross=layout(s)
    w,xml=install(m)
    need(w.robot.sources['urdf_sha256']==MODEL,'wrong model')
    root=ET.fromstring(xml)
    world=root.find('worldbody')
    for e in [*world.findall('light'),*root.findall('.//site')]:
        if e.tag=='light':world.remove(e)
        else:e.set('rgba','0 0 0 0')
    for e in world.findall('geom'):
        e.set('rgba','.24 .22 .2 1')
    ground=world.find("geom[@name='floor']")
    color=((.40,.40,.40),(.31,.43,.55),(.59,.38,.23),(.58,.58,.49))[(int(s[1:])-801)//8]
    ground.set('rgba',vec([*color,1]))
    body=world.find("body[@name='base_link']")
    for e in body.iter('geom'):
        e.set('rgba',PAINT)
        e.set('group','1')
    visual=ET.SubElement(root,'visual')
    ET.SubElement(visual,'global',offwidth='160',offheight='96')
    ET.SubElement(visual,'quality',offsamples='0')
    ET.SubElement(visual,'headlight',ambient='1 1 1',diffuse='0 0 0',specular='0 0 0')
    for deg in (0,50):
        angle=math.radians(deg)
        vertical=np.array([0.,0.,1.])
        normal=math.cos(angle)*vertical-math.sin(angle)*fwd
        up=-math.cos(angle)*fwd-math.sin(angle)*vertical
        ET.SubElement(world,'camera',name='view'+str(deg),pos=vec(center+6*normal),
            xyaxes=vec([*cross,*up]),orthographic='true',fovy='3')
    actor=ET.SubElement(world,'body',name='actor',mocap='true',pos='0 0 -3')
    ET.SubElement(actor,'geom',name='target',type='cylinder',size='.14 .85',rgba='.92 .12 .18 1')
    rendered=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    need(rendered.nq==23 and rendered.ngeom==w.model.ngeom+1 and
         np.count_nonzero(rendered.geom_group==1)==35,'articulation')
    for field in ('jnt_axis','jnt_qposadr','qpos0','body_pos','body_quat','geom_pos','geom_quat','geom_size'):
        a=getattr(w.model,field)
        np.testing.assert_array_equal(a,getattr(rendered,field)[:len(a)])
    return rendered,center,cross,tuple(int(i) for i in w.qi),sha256(xml.encode()).hexdigest()

def samples(r,c,model,qi):
    f=HERE/r['source']
    need(f.resolve()==f and f.is_relative_to(HERE/'三维') and sha(f)==r['trace'],'missing trace')
    with np.load(f) as z:
        order=tuple(int(model.joint(n).qposadr[0]) for n in z['axis'])
        need(order==qi,'axes')
        x=z['plant'][:1000]
    need(x.shape==(1000,45) and np.isfinite(x).all(),'truncated feedback')
    t0=c['reference']-1648
    first=20+(t0-20)%50
    clock=range(first,first+20000,50)
    need(len(clock)==400 and t0 in clock,'clock')
    for t in clock:
        j=index(t)
        need((j+1)*20<=t<(j+2)*20,'noncausal')
        q=np.empty(23)
        q[:7]=x[j,:7]
        q[list(qi)]=x[j,13:29]
        yield t,q,position('medium' if c['target'] else 'empty',c['side'],t-t0)

class Projection:
    def __init__(self,s):
        self.m,self.center,self.axis,self.order,self.digest=model(s)
        self.d=mj.MjData(self.m)
        self.render=mj.Renderer(self.m,height=96,width=160)
        self.normal=self.m.geom('target').rgba.copy()
        self.hide=mj.MjvOption()
        self.hide.geomgroup[1]=0
        self.show=mj.MjvOption()
        self.marks=self.m.geom_group==1
        self.target=self.m.geom('target').id

    def frame(self,view,q,x,hidden=False):
        if q is not None:self.d.qpos[:]=q
        self.d.mocap_pos[0]=(0,0,-3) if x is None else self.center+x*self.axis+(0.,0.,.85)
        mj.mj_forward(self.m,self.d)
        self.render.update_scene(self.d,camera='view'+str(view),scene_option=self.hide if hidden else self.show)
        return self.render.render()

    def labels(self,view,x):
        # Inference is already complete. Render target alone for comparison.
        self.render.enable_segmentation_rendering()
        mask=self.render.render()[:,:,0]
        body=np.count_nonzero(self.marks[mask[36:60].clip(min=0)])
        visible=np.count_nonzero(mask==self.target)
        alone=0
        if x is not None:
            self.render.update_scene(self.d,camera='view'+str(view),scene_option=self.hide)
            alone=np.count_nonzero(self.render.render()[:,:,0]==self.target)
        self.render.disable_segmentation_rendering()
        need(0<=visible<=alone,'occlusion')
        return int(body),int(visible),int(alone)

    def replay(self,r,c,view,paint=False):
        self.m.geom('target').rgba[:]=[.035,.76,.87,1] if paint else self.normal
        ref=self.frame(view,None,None,True)
        detectors=[Observer(ref),MaskObserver(ref)]
        rows=[]
        digest=sha256(ref.tobytes())
        for t,q,x in samples(r,c,self.m,self.order):
            frame=self.frame(view,q,x)
            votes=[o.sample(t,frame) for o in detectors]
            digest.update(frame.tobytes())
            body,visible,alone=self.labels(view,x)
            rows.append((t,arrival(t),body,visible,alone,x is not None,*votes))
        return rows,digest.hexdigest()
