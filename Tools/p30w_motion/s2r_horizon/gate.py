"""Screen a frozen proposal using development residuals. No simulation state at inference."""
import math
from pathlib import Path
import numpy as np
from s2r_mission import controller as c,fit
from s2r_mission.branch import m,require,csv_out,g

PLAN=g.ROOT/'unit_tests/task_p30w_s2r_horizon/main/plan.md'


def admit(gains,eligible,margin):
    if not math.isfinite(margin) or margin<0:return 0
    best=c.choose(gains,eligible)
    return best if best and gains[best]-gains[0]>c.THRESHOLD+margin else 0


def conservative(errors):
    a=np.asarray(errors,dtype=float)
    if not len(a) or a.ndim!=1 or not np.isfinite(a).all():raise ValueError('invalid residuals')
    return max(0.,float(np.sort(a)[math.ceil(.9*(len(a)-1))]))


def calibrate(src):
    x,y,keys,_=fit.examples(src/'物理分支')
    train=np.asarray([a[-1]=='train' for a in keys])
    layout=np.asarray([a[0] for a in keys])
    require(train.sum()==336 and len(set(layout[train]))==16,'training')
    records=[]
    for name in sorted(set(layout[train])):
        fit_mask=train & (layout!=name)
        model=c.train(x[fit_mask],y[fit_mask])
        for i in np.flatnonzero(train & (layout==name)):
            site,step,k,_=keys[i]
            arm,ok,gains=c.predict(model,x[i])
            cost=y[i,0]-y[i,arm]
            records.append(dict(site=site,step=step,k=k,calibration=int(fit_mask.sum()),
                eligible=int(ok),arm=arm,predicted=gains[arm],measured=cost,residual=gains[arm]-cost))
    errors=[a['residual'] for a in records if a['arm']]
    require(len(errors)==59 and len(records)==336,'out of fold')
    return conservative(errors),records


class Screen(c.Terminal):
    def __init__(self,model,margin):
        super().__init__(model)
        self.margin=margin
    def tick(self,x,y,theta,goal,h,raw,permit):
        original=super().tick(x,y,theta,goal,h,raw,permit)
        if self.decision:
            _,inside,gains=self.decision
            self.action=admit(gains,inside,self.margin)
            if not self.action:return list(raw) if permit else [0.,0.,0.]
        return original


def factory(margin):
    def make(model):return Screen(model,margin)
    return make
