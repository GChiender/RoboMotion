"""Deterministic area-sampled RGB for simulated cameras, before any fault injection."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from s2r_lighting.scene import LENS
from s2r_interleave.repeat_sim import BASE,PINS,digest,scene_view,quantize

def inputs(q,cam,point):
    q=np.ascontiguousarray(q,dtype=np.float64)
    if q.shape!=(7,) or not np.isfinite(q).all() or abs(q[3:]@q[3:]-1)>1e-6 or cam not in (0,1):
        raise ValueError('camera coordinates')
    if point is not None:
        point=np.ascontiguousarray(point,dtype=np.float64)
        if point.shape!=(2,) or not np.isfinite(point).all():raise ValueError('marker')
    return q,point

@lru_cache(2)
def integrated(scale):
    source=BASE/'s2r_lighting/rays.cc'
    if scale not in (2,4) or digest(source)!=PINS['s2r_lighting/rays.cc']:
        raise ValueError('unknown renderer')
    text=source.read_text()
    start='for(int v=0;v<54;v++)for(int u=0;u<96;u++){'
    expanded=start+f'''
        double sum[3]={{}};
        for(int sy=0;sy<{scale};sy++)for(int sx=0;sx<{scale};sx++){{'''
    edits={start:expanded,
        'u-47.5':f'u*{scale}+sx-{48*scale-.5}',
        'v-26.5':f'v*{scale}+sy-{27*scale-.5}',
        'out+=3;':f'''}} for(int channel=0;channel<3;channel++)
            out[channel]=clamp(int(sum[channel]/{scale**2}.+.5),0,255);
        out+=3;'''}
    for j,k in enumerate('rgb'):
        edits[f'out[{j}]=clamp(int((color.{k}+light)*gain+.5),0,255);']=f'sum[{j}]+=(color.{k}+light)*gain;'
    for old,new in edits.items():
        if text.count(old)!=1:raise ValueError('unknown equation')
        text=text.replace(old,new)
    with TemporaryDirectory(prefix='area-sampled-') as d:
        path=Path(d)/'area.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-x','c++','-','-o',str(path)],
                       input=text.encode(),check=True)
        fn=ct.CDLL(str(path)).camera
        fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]+[ct.c_double]*4
        fn.restype=None
        return fn

def area(self,q,cam,point,scale):
    q,p=inputs(q,cam,point)
    data=np.empty((54,96,3),np.uint8)
    f,k,offset=LENS[cam]
    integrated(scale)(q.ctypes.data,cam,self.world.ctypes.data,self.n,None if p is None else p.ctypes.data,
                      data.ctypes.data,f*scale,k,offset,self.power)
    return data

def mean4(self,q,cam,point=None):
    return area(self,q,cam,point,4)

def mean2(self,q,cam,point=None):
    return area(self,q,cam,point,2)

def reference(self,q,cam,point,scale):
    q,p=inputs(q,cam,point)
    data=scene_view(self,q,cam,p,scale)
    return quantize(data.reshape(54,scale,96,scale,3).mean((1,3)))

def reference4(self,q,cam,point=None):
    return reference(self,q,cam,point,4)

def reference2(self,q,cam,point=None):
    return reference(self,q,cam,point,2)
