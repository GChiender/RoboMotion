"""Distorted rays in a world with the same graded floor as the DW simulation."""
from pathlib import Path
from functools import lru_cache
from tempfile import TemporaryDirectory
import subprocess,ctypes as ct
from PIL import Image
import numpy as np

LENS=((390.34242244*.15,.10853026421,.42),(393.90237173*.15,.11323915026,.44))

@lru_cache(maxsize=1)
def compile_rays():
    with TemporaryDirectory(prefix='offline-rays-') as directory:
        output=Path(directory)/'rays.so'
        subprocess.run(['g++','-std=c++17','-O3','-ffp-contract=off','-fPIC','-shared',str(Path(__file__).with_name('rays.cc')),'-o',str(output)],check=True)
        render=ct.CDLL(str(output)).camera
        render.argtypes=[ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_double,ct.c_double,ct.c_double]
        render.restype=None
        return render

class Room:
    def __init__(self,scene,power=1.25):
        if not np.isfinite(power) or not 0<=power<=3:raise ValueError("light power")
        self.power=power
        self.render=compile_rays()
        if len(scene['size'])!=2 or any(len(b)!=5 for b in scene['boxes']):raise ValueError('map')
        self.world=np.array([*scene['size'],*(x for b in scene['boxes'] for x in b)],dtype=float)
        if not np.isfinite(self.world).all():raise ValueError('geometry')
        self.n=len(scene['boxes'])

    def frame(self,q,cam,point=None):
        q=np.ascontiguousarray(q,dtype=float)
        if q.shape!=(7,) or not np.isfinite(q).all() or abs(q[3:]@q[3:]-1)>1e-6 or cam not in (0,1):raise ValueError('camera coordinates')
        if point is not None:
            point=np.ascontiguousarray(point,dtype=float)
            if point.shape!=(2,) or not np.isfinite(point).all():raise ValueError('marker')
        data=np.empty((54,96,3),np.uint8)
        self.render(q.ctypes.data,cam,self.world.ctypes.data,self.n,None if point is None else point.ctypes.data,data.ctypes.data,*LENS[cam],self.power)
        return data

def render(scene,pose,cam,point=None):
    return Image.fromarray(Room(scene).frame(pose,cam,point))
