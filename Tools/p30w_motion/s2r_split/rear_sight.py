"""Instrument the pinned CPU ray caster to report each hit without changing RGB."""
import ctypes as ct
from functools import lru_cache
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import numpy as np
from s2r_lighting.scene import LENS
from s2r_interleave.repeat_sim import BASE,PINS,digest
from .rear import inputs

@lru_cache(None)
def instrument():
    source=BASE/'s2r_lighting/rays.cc'
    if digest(source)!=PINS['s2r_lighting/rays.cc']:raise ValueError('ray version')
    text=source.read_text()
    for old,new in [('unsigned char *out','double *out'),
        ('out+=3;','out[3]=id;out[4]=face;out[5]=x;out[6]=y;out[7]=z;out+=8;')]:
        if text.count(old)!=1:raise ValueError('ray geometry')
        text=text.replace(old,new)
    with TemporaryDirectory(prefix='visibility-') as d:
        dest=Path(d)/'visible.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared','-x','c++','-','-o',str(dest)],
                       input=text.encode(),check=True)
        fn=ct.CDLL(str(dest)).camera
        fn.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]+[ct.c_double]*4
        fn.restype=None
        return fn

def geometry(room,q,cam,point=None):
    q,p=inputs(q,cam,point)
    data=np.empty((54,96,8),np.float64)
    instrument()(q.ctypes.data,cam,room.world.ctypes.data,room.n,None if p is None else p.ctypes.data,
                 data.ctypes.data,*LENS[cam],room.power)
    return data[:,:,:3].astype(np.uint8),data[:,:,3:]

def describe(t):
    kind,face,x,y,_=t.transpose(2,0,1)
    wall=kind==-1
    counts={'x0':wall&(face==0)&(x<.01),'xmax':wall&(face==0)&(x>=.01),
            'y0':wall&(face==1)&(y<.01),'ymax':wall&(face==1)&(y>=.01),
            'ceiling':kind==-2,'floor':kind==-3,'marker':kind==-4,'cabinet':kind>=0}
    out={k:int(v.sum()) for k,v in counts.items()}
    if sum(out.values())!=54*96:raise ValueError('unmapped ray')
    return out
