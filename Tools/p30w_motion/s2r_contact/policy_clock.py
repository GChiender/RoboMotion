"""Use the local Ruckig bridge in the existing offline audit. Build only under this test's scratch."""
import ast
import ctypes
import os
from pathlib import Path
import subprocess
import tempfile
from functools import lru_cache

import numpy as np
from .policy import MS,prior,require,latest

ROOT=Path(__file__).resolve().parents[3]
WORK=ROOT/'unit_tests/task_p30w_s2r_contact/policy'
BRIDGE=ROOT/'unit_tests/task_p30w_sim_real/policy/cutoff_audit.py'
LIB=Path('/opt/ros/humble/lib/x86_64-linux-gnu/libruckig.so')


def choose(variants,ages_us):
    return max(variants,key=lambda r:(r['active_hits'],-r.get('wheel',0),
                              np.min(abs(ages_us-r['guard_us']))))['guard_us']


def full_request(raw,ticks,lag):
    require(0<=lag<=2000,'noncausal')
    t=raw['cmd_board_ns']
    index=latest(t,ticks-lag*1000)
    require(max(ticks-t[index])<=52*MS,'missing SE2')
    return raw['cmd'][index]


@lru_cache(1)
def native():
    assignments=[n for n in ast.parse(BRIDGE.read_text()).body if isinstance(n,ast.Assign)
                  and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='BRIDGE']
    require(len(assignments)==1,'bridge')
    code=ast.literal_eval(assignments[0].value)
    with tempfile.TemporaryDirectory(dir=WORK) as tmp:
        dll=Path(tmp)/'profile.so'
        subprocess.run(['/usr/bin/g++','-std=c++17','-fPIC','-shared','-O1','-I/opt/ros/humble/include',
                       '-x','c++','-','-x','none','-o',str(dll),str(LIB),'-Wl,-rpath,'+str(LIB.parent)],
                       input=code.encode(),check=True,env={**os.environ,'TMPDIR':tmp})
        fn=ctypes.CDLL(str(dll)).smooth
    arg=np.ctypeslib.ndpointer(dtype='float64',flags='C_CONTIGUOUS')
    fn.argtypes=[ctypes.c_int,arg,arg,arg,arg,ctypes.c_int]
    fn.restype=ctypes.c_int
    return fn


def smooth(request,sync=True):
    v=np.array(request,dtype=float,order='C',copy=True)
    cfg=prior.CFG
    v[:,0]*=np.where(v[:,0]>=0,cfg['velocity_x_forward_scale'],cfg['velocity_x_backward_scale'])
    v[:,1]*=cfg['velocity_y_scale']
    v[:,2]*=cfg['velocity_yaw_scale']
    out=np.zeros_like(v)
    args=[np.asarray(cfg[k],float) for k in ('max_acceleration','max_jerk')]
    require(native()(len(v),v,out,*args,int(sync))==0 and np.isfinite(out).all(),'Ruckig failed')
    return out
