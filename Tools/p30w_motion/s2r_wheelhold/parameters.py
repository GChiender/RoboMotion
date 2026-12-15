from dataclasses import dataclass
import math
from statistics import mean

LEFT=('左横移_003','左横移_005')
RIGHT=('右横移_001','右横移_002')
DEVELOP=LEFT
MEASURES=('group_mae','axis_mae','first_rms')
@dataclass(frozen=True)
class Arm:
    name:str
    feed:bool=True
    gain:float=1.
    rotor:float=0.
    visc:float=1.
    mu:float=.7
    tc:float=.005
    loss:float=0.
    stiff:bool=False

CHOICES=[Arm('SR9'),Arm('no_hold',feed=False),Arm('gain485',gain=.485),
    Arm('rotor003',rotor=.003),Arm('rotor010',rotor=.010),
    Arm('visc05',visc=.5),Arm('visc15',visc=1.5),
    Arm('mu55',mu=.55),Arm('mu85',mu=.85),Arm('tc3',tc=.003),Arm('tc8',tc=.008)]
CHOICES += [Arm(f'loss{n:03}_{tag}',loss=n/100,stiff=tag=='firm')
            for tag in ('std','firm') for n in (10,25,50,75,100,150)]
GRID={c.name:c for c in CHOICES}
def choose(rows,names):
    if len(names)!=len(set(names)) or not set(names)<=set(GRID) or 'SR9' not in names:
        raise ValueError('search roster')
    cells={(r['clip'],r['arm']):r for r in rows}
    if len(cells)!=len(rows) or set(cells)!={(s,k) for s in LEFT for k in names}:
        raise ValueError('incomplete grid or calibration leak')
    for r in rows:
        if r['valid'] and any(not math.isfinite(r[m]) or r[m]<0 for m in MEASURES):
            raise ValueError('invalid score')
    for s in LEFT:
        if not cells[s,'SR9']['valid'] or min(cells[s,'SR9'][m] for m in MEASURES)<=0:
            raise ValueError('reference')
    scores=[]
    for k in names:
        valid=all(cells[s,k]['valid'] for s in LEFT)
        score=mean(cells[s,k][m]/cells[s,'SR9'][m] for s in LEFT for m in MEASURES) if valid else None
        scores.append(dict(arm=k,valid=valid,loss=score))
    best=min((r['loss'],r['arm']) for r in scores if r['arm']!='SR9' and r['valid'])
    return best[1],scores

def interval(ref,estimated):
    if ref is None or estimated is None:return 'unknown'
    a,b=ref;c,d=estimated
    if not a<b or not c<d or not all(map(math.isfinite,(a,b,c,d))):raise ValueError('bad bounds')
    lo,hi=c-b,d-a
    return 'within' if -4<=lo<=hi<=4 else 'outside' if hi< -4 or lo>4 else 'uncertain'

def screen(base,candidate):
    if not len(base) or len(candidate)!=len(base) or any(x<0 or not math.isfinite(x) for x in [*base,*candidate]):
        raise ValueError('incomplete comparison')
    return all(b<=1.10*a for a,b in zip(base,candidate))

def columns(labels):
    if sorted(labels)!=['FL','FR','RL','RR']:raise ValueError('wheel labels')
    return [labels.index(k) for k in ('FL','FR','RL','RR')]
