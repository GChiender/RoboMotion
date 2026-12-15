"""Offline-only rear HOLD leg target shaping after the original split handoff."""
import numpy as np

CASES={'base':None,'rate2':(40,2.),'rate3':(40,3.),'rate4':(40,4.),
       'rate5':(40,5.),'ema25':(40,-.25),'ema50':(40,-.50)}
CASES.update(lead05=(40,.5),lead1=(40,1.),lead2=(40,2.),lead3=(40,3.))
CASES.update({f'lead{n}_{k}':(k,n) for k in (12,24,32) for n in (2,4)})
CASES.update({f'anchor{n}':(40,n/100) for n in (25,50,75)})
CASES.update({f'{joint}{n}':(40,n) for joint in ('thigh','calf') for n in (-1,2,4)})
CASES.update({f'trend{n}_{k}_{end}':(k,n) for k in (24,32,40) for n in (4,6) for end in (60,100)})
PARTS={'front':(0,1,4,5,8,9),'rear':(2,3,6,7,10,11),'hip':(0,1,2,3),'nohip':tuple(range(4,12)),'nothigh':(0,1,2,3,8,9,10,11),'nocalf':tuple(range(8))}
CASES.update({f'part_{part}':(24,4) for part in PARTS})
CASES.update({f'prox{n}_{c}':(24,n) for n in (4,6,8) for c in (0,1,2)})
CASES.update({f'shape{n}_{c}_{k}':(k,n) for n in (6,8) for c in (0,1,2) for k in (24,32)})
DEFAULT='prox6_1'


class Filter:
    """Call once per 20 ms policy cycle with delivered HOLD status, SE2 and MIT."""
    def __init__(self,arm=DEFAULT):
        if arm not in CASES:raise ValueError('unknown profile')
        self.arm=arm
        self.config=CASES[arm]
        self.ticks=0
        self.last=None
        self.raw=None
        self.recent=[]

    def step(self,rear_hold,cmd,y):
        if not isinstance(rear_hold,(bool,np.bool_)) or np.shape(cmd)!=(3,) or np.shape(y)!=(16,6) or not (
               np.isfinite(cmd).all() and np.isfinite(y).all()):
            raise ValueError('invalid control sample')
        y=np.asarray(y)
        if y.dtype!=np.float64:y=y.astype(float)
        if not rear_hold or np.max(np.abs(cmd))>1.e-10:
            self.ticks=0
            self.last=None
            self.recent=[]
            return y
        t=self.ticks
        self.ticks+=1
        leg=y[:12,0]
        prior,self.raw=self.raw,leg.copy()
        self.recent=self.recent[-4:]+[self.raw]
        if self.config and self.last is not None and self.config[0]<=t<140:
            _,limit=self.config
            alpha=max(0.,(t-100)/40.)
            if self.arm.startswith(('shape','prox')):
                if self.arm.startswith('shape') and self.config[0]==24:alpha=max(alpha,(35.-t)/12)
                gain=np.repeat([limit,limit,int(self.arm.split('_')[1])],4)
                wanted=leg+np.clip(gain*(leg-self.recent[0])/4,-.024,.024)
            elif self.arm.startswith('part'):
                ix=list(PARTS[self.arm[5:]])
                wanted=leg.copy()
                wanted[ix]+=np.clip(leg[ix]-self.recent[0][ix],-.024,.024)
            elif self.arm.startswith('trend'):
                alpha=min(1.,max(0.,(t-int(self.arm.split('_')[2]))/40.))
                wanted=leg+np.clip(limit*(leg-self.recent[0])/4,-.024,.024) if alpha<1 else leg
            elif self.arm.startswith(('thigh','calf')):
                idx=slice(4,8) if self.arm.startswith('thigh') else slice(8,12)
                wanted=leg.copy()
                wanted[idx]+=np.clip(limit*(leg[idx]-prior[idx]),-.012,.012)
            elif self.arm.startswith('anchor'):
                if t==self.config[0]:self.anchor=prior
                wanted=leg+limit*(self.anchor-leg)
            elif self.arm.startswith('lead'):
                wanted=leg+np.clip(limit*(leg-prior),-.012,.012)
            elif limit<0:
                wanted=self.last-limit*(leg-self.last)
            else:
                wanted=self.last+np.clip(leg-self.last,-limit*.001,limit*.001)
            if not np.array_equal(leg,wanted):
                y=y.astype(float,copy=True)
                leg=y[:12,0]=wanted+alpha*(leg-wanted)
        self.last=leg.copy()
        return y


def reconstruct(holds,cmd,leg,arm=DEFAULT):
    """Reconstruct issued legs on logged commands and unshaped split output."""
    active=np.asarray(holds)
    command=np.asarray(cmd)
    raw=np.asarray(leg,dtype=float)
    n=len(active)
    if active.shape!=(n,) or not np.isin(active,[0,1]).all() or command.shape!=(n,3) or raw.shape!=(n,12):
        raise ValueError('invalid shape or lock')
    if not np.isfinite(raw).all() or not np.isfinite(command).all():
        raise ValueError('invalid sample')
    out=raw.copy()
    if arm=='base':
        return out
    if not arm.startswith(('prox','shape')) or arm not in CASES:
        raise ValueError('only formal comparison arms are supported')
    start,hip=CASES[arm]
    calf=int(arm.split('_')[1])
    gain=np.array([hip]*8+[calf]*4)
    zero=active.astype(bool)&(np.abs(command).max(axis=1)<=1.e-10)
    rows=np.arange(n)
    clock=rows-np.maximum.accumulate(np.where(zero,-1,rows))-1
    pick=rows[(clock>=start)&(clock<140)]
    t=clock[pick]
    fade=np.maximum(0.,(t-100)/40.)
    if arm.startswith('shape') and start==24:
        fade=np.maximum(fade,(35.-t)/12)
    before=raw[pick]
    lead=before+np.clip((before-raw[pick-4])*gain/4,-.024,.024)
    out[pick]=lead+fade[:,None]*(before-lead)
    return out
