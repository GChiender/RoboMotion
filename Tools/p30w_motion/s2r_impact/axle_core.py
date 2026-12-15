"""Offline equal-wheel contact profiles, no change to the source model."""
from itertools import product
from s2r_reserve import rr_roll as rr
import numpy as np

SPRING=(.005,.002,.010)
SHAPE=((.90,.95,.001),(.60,.90,.006),(.30,.80,.012))
DEPTH=(.003,.0015,.006)
DRIVE=((.018,1.5),(.0135,.5),(.018,0.))
GRID={'m57' if not i else f'a{i:02}':v for i,v in enumerate(product(SPRING,SHAPE,DEPTH,DRIVE))}

def change(eng,origin,mode):
    rr.NEED(mode in GRID or mode=='base','mode')
    rr.change(eng,origin,'base' if mode=='base' else 'm57')
    if mode in ('m57','base'):return .003
    m=eng.world.model
    spring,shape,depth,drive=GRID[mode]
    ids=[0,*[m.geom(k+'_foot_0').id for k in ['FL','FR','RL','RR']]]
    m.geom_solref[ids,0]=spring
    m.geom_solimp[ids,:3]=shape
    v=eng.world.vi[-4:]
    m.dof_armature[v],m.dof_frictionloss[v]=drive
    rr.mj.mj_setConst(m,rr.mj.MjData(m))
    return depth
