"""Synthetic U crossing. The renderer and the visibility labels stay outside the observer."""
from hashlib import sha256
import json, math
from pathlib import Path
import numpy as np
import mujoco as mj
from .vision import Observer,SHAPE

MAPS=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_coasting/main/地图'
PINS={'地图':'29afed7862a33e547fee65c6678557e4bda24931d3de778f20b40790eb0a3bc3',
      '路线':'b0366580f851462c110c89daf95bee6a76dcae45ff3f4d56fc241dc698e212b4'}
SITES=('U801','U809','U817','U825')
VARIANTS=('normal','dim','occluded','camouflage','step')
CASES=('inbound','fast','retreat','empty')
TIMES=range(-250,6101,50)

def maps():
    out=[]
    for name,pin in PINS.items():
        raw=(MAPS/(name+'.json')).read_bytes()
        if sha256(raw).hexdigest()!=pin:
            raise ValueError('layout changed')
        out.append(json.loads(raw))
    return out

def layout(site):
    atlas,routes=maps()
    d=atlas[site]
    x,y=d['start']
    a,b=routes[site][0][0]
    h=math.atan2(b-y,a-x)
    fwd=np.array((math.cos(h),math.sin(h),0.))
    cross=np.array((-fwd[1],fwd[0],0.))
    center=np.array((x,y,0.))+1.4*fwd
    return d,center,fwd,cross

def vec(x):
    return ' '.join(str(float(a)) for a in x)

def scene(site,variant):
    d,center,fwd,cross=layout(site)
    axis=vec([*cross,*(-fwd)])
    floor=((.40,.40,.40),(.31,.43,.55),(.59,.38,.23),(.58,.58,.49))[(int(site[1:])-801)//8]
    target=(.92,.12,.18) if variant!='camouflage' else tuple(c+.025 for c in floor)
    level=.22 if variant=='dim' else 1.
    light=vec([level]*3)
    bodies=[]
    for x,y,u,v,z in d['boxes']:
        pos=vec(((u+x)/2,(v+y)/2,z/2))
        size=vec(((u-x)/2,(v-y)/2,z/2))
        bodies.append(f'<geom type="box" pos="{pos}" size="{size}" rgba=".24 .22 .2 1"/>')
    if variant=='occluded':
        for side in (-1,1):
            p=center+side*1.48*cross+(0.,0.,2.1)
            bodies.append(f'<geom type="box" pos="{vec(p)}" xyaxes="{axis}" size=".76 .52 .04" rgba=".3 .2 .4 1"/>')
    xml=f"""<mujoco>
        <visual><global offwidth="160" offheight="96"/><quality offsamples="0"/>
        <headlight ambient="{light}" diffuse="0 0 0" specular="0 0 0"/></visual>
        <worldbody>
        <camera name="top" pos="{vec(center+(0.,0.,6.))}" xyaxes="{axis}" orthographic="true" fovy="3"/>
        <geom type="box" pos="8.2 5.6 -.05" size="8.2 5.6 .05" rgba="{vec(floor)} 1"/>
        {''.join(bodies)}
        <body name="actor" mocap="true" pos="0 0 -3">
        <geom name="target" type="cylinder" size=".14 .85" rgba="{vec(target)} 1"/>
        </body></worldbody></mujoco>"""
    return mj.MjModel.from_xml_string(xml),center,cross

def entry(case):
    return {'inbound':2060,'fast':824,'medium':1648,'retreat':None,'empty':None}[case]

def position(case,side,t):
    if side not in (-1,1):
        raise ValueError('side')
    if t<0 or case=='empty':
        return None
    if case=='retreat':
        return -side*(1.02+t*.0005) if t<=1460 else None
    start=entry(case)
    if t<=start:
        return side*(-1.75+1.03*t/start)
    if t<=start+1440:
        return side*(-.72+(t-start)*.001)
    if start+2540<=t<=start+3980:
        return side*(.72-(t-start-2540)*.001)
    return None

def observe(site,variant,cases=CASES,truth=True):
    model,center,axis=scene(site,variant)
    data=mj.MjData(model)
    with mj.Renderer(model,height=SHAPE[0],width=SHAPE[1]) as render:
        def draw(x,t):
            data.mocap_pos[0]=(0,0,-3) if x is None else center+x*axis+(0.,0.,.85)
            if variant=='step':
                model.vis.headlight.ambient[:]=.48 if 50<=t<=1100 else 1.
            mj.mj_forward(model,data)
            render.update_scene(data,camera='top')
            return render.render()

        ref=draw(None,-300)
        for case in cases:
            for side in ((1,) if case=='empty' else (-1,1)):
                det=Observer(ref)
                for t in TIMES:
                    x=position(case,side,t)
                    im=draw(x,t)
                    result=det.sample(t,im)
                    visible=0
                    if truth and x is not None:
                        render.enable_segmentation_rendering()
                        mask=render.render()
                        visible=int(((mask[:,:,0]==model.geom('target').id)&(mask[:,:,1]==int(mj.mjtObj.mjOBJ_GEOM))).sum())
                        render.disable_segmentation_rendering()
                    yield dict(site=site,side=side,variant=variant,case=case,t_ms=t,delivery_ms=t+80,
                               **result,position_m=None if x is None else round(x,5),visible_px=visible,
                               rgb_sha256=sha256(im.tobytes()).hexdigest())
