"""Independent, fixed-frame and joint-frame pose estimators using identical synthetic optics."""
from itertools import product
import numpy as np
from s2r_foresight.localize import Room,pose,unit,choose
from s2r_foresight.localize_refine import plans
from .loc import polish,distant,verdict,BOUNDS

GRID=tuple((x,y,z,0,0,0) for x,y,z in product(range(-100,101,20),range(-100,101,20),range(-5,6)))
STEPS=((True,(2,2,2),(10,1,1)),(False,(4,4,4),(5,5,.25)),(True,(3,3,3),(5,.25,.25)),
       (False,(3,3,3),(3,3,.125)),(True,(3,3,3),(2,.125,.125)),(False,(3,3,3),(1,1,.0625)))
NAMES=('grid1','grid5','joint1','joint5')
AXES=('dx','dy','yaw','height','pitch','roll')

class Search:
    def __init__(self,scene,anchor,images):
        self.rooms={k:Room(scene,k) for k in (.75,1.25,1.75)}
        self.length=scene['size'][0]
        self.anchor=anchor
        self.images=images
        self.matrix=np.vstack([q for x in images for q in [x[-1],x.mean(axis=0)]])
        self.cache={}

    def vector(self,d,power=1.25):
        return unit(self.rooms[power].frame(pose(self.length,self.anchor,d),1))

    def grade(self,d):
        p=tuple(d)
        if p not in self.cache:self.cache[p]=self.matrix@self.vector(d)
        return self.cache[p]

    def grid(self,i):
        def fine(d):
            for att,bounds,steps in STEPS:
                shifts=[np.arange(-n,n+1)*step for n,step in zip(bounds,steps)]
                d=max(plans(d,shifts,att),key=lambda x:self.grade(x)[i])
            return np.asarray(d,dtype=float)
        seeds=choose({d:self.grade(d)[i] for d in GRID})
        return tuple(fine(s) for s in seeds)

    def evaluate(self,i,roots,joint):
        u=self.matrix[i]
        branches=[polish(self.vector,u,s) for s in roots] if joint else roots
        best=max(branches,key=lambda d:self.grade(d)[i])
        # Keep best estimate fixed while searching for contradictory explanations.
        alt=[d for d in branches if distant(d,best)]
        if joint:
            for k,h in enumerate((20.,20.,.5)):
                for side in (1,-1):
                    x=best.copy();x[k]+=side*(h+.001)
                    if np.all(abs(x)<=BOUNDS):
                        alt.append(polish(self.vector,u,x,exclude=best))
        distinct=bool(alt)
        other=max(alt,key=lambda d:self.grade(d)[i]) if distinct else best
        images=self.images[i//2]
        evals=images@self.vector(best)
        relation=evals-images@self.vector(other)
        if i%2==0:evals=evals[-1:];relation=relation[-1:]
        label=verdict(best,other,evals,relation)
        avg=float(relation.mean())
        # Use the same, already chosen poses under two alternate light levels.
        margins=[]
        for power in (.75,1.75):
            margins.append(float(u@(self.vector(best,power)-self.vector(other,power))))
        if label=='fit' and min(margins)<=0:label='lighting'
        gap=np.hypot(*(best[:2]-other[:2]))
        jack=float(min((relation.sum()-relation)/4)) if i%2 else None
        return dict(**dict(zip(AXES,best)),**dict(zip(('alt_'+a for a in AXES),other)),status=label,
              corr=float(evals.mean()),min_corr=float(evals.min()),margin=avg,min_gap=float(relation.min()),
              jack=jack,dark=margins[0],bright=margins[1],separation_mm=gap,separation_deg=abs(best[2]-other[2]),
              distinct=int(distinct),candidates=len(alt))

    def solve(self,index):
        roots=[self.grid(i) for i in (2*index,2*index+1)]
        return {name:self.evaluate(2*index+j%2,roots[j%2],j>=2) for j,name in enumerate(NAMES)}
