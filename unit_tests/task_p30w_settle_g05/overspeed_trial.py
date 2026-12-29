"""The overlap is conditional on measured yaw remaining below the reference limit."""
import sys,numpy as np
import gyro_handover as gy
from return_pose import ROOT,analyze,inspect,compare
from core_v03.controller import YAW_CAP
from post_hip import Bound
original=gy.carry
def safe(speed,gyro):
    return -gyro[2]<=YAW_CAP and original(speed,gyro)
gy.carry=safe

def probe(job):
    label,k=job
    return dict(label=label,**inspect(k,gy.SenseSwitch if label=='restart' else Bound))
def one(k):return inspect(k,gy.SenseSwitch)
if __name__=='__main__':
    keys=[('step',mu,-1.3,n,5,1,150)for mu in (.5,.9,.7)for n in range(150,174)]
    analyze(ROOT/sys.argv[1],['restart','active'],keys,7,probe)
