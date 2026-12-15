"""Effect of stale columns on archived synthetic views. No new pixels or controller inputs."""
from typing import NamedTuple
import numpy as np


class Vote(NamedTuple):
    raw: int
    vote: int
    full: int
    red: int


def columns(img):
    """Sufficient statistics of the frozen RGB classifier and its full-height diagnostic."""
    if img.shape!=(54,96,3) or img.dtype!=np.uint8:
        raise ValueError('RGB camera')
    r,g,b=img.transpose(2,0,1)
    a=img[[6,14,22]].astype(np.int16)
    btm=img[[47,39,31]]
    return np.column_stack((
        (r>=45).sum(0),
        ((r>165)&(g<94)&(b<94)).sum(0),
        (img<45).all(2).sum(0)*5>54*4,
        abs(a-btm).max((0,2))<=18,
        np.ptp(img,axis=0).max(1)<=18,
    ))


def judge(stats):
    if stats.shape!=(96,5):raise ValueError('shape')
    lit,red=map(int,stats[:,:2].sum(axis=0))
    raw=2 if lit<96*54//3 else int(red>=9)
    left=stats[:12,2:].sum(axis=0)
    right=stats[-12:,2:].sum(axis=0)
    dark,six,full=np.maximum(left,right)
    quick=raw or (2 if dark==12 else 0)
    return Vote(raw,quick or (2 if six>=10 else 0),quick or (2 if full>=10 else 0),red)


def change(now,old,side,width):
    if side not in ('left','right') or type(width)!=int or not 0<=width<=96:
        raise ValueError('strip')
    if now.shape!=old.shape or now.shape!=(96,5):raise ValueError('statistics')
    sl=slice(0,width) if side=='left' else slice(96-width,96)
    result=now.copy()
    result[sl]=old[sl]
    return result


def first(ms,codes,observe):
    """First consumed nonzero and first consumed marker. Never treat unknown as an alarm."""
    if len(ms)!=len(codes) or any(m<=n for n,m in zip(ms,ms[1:])):raise ValueError('clock')
    events=[]
    for stamp,v in zip(ms,codes):
        if v not in (0,1,2):raise ValueError('invalid code')
        if stamp in observe:
            t=observe[stamp]
            if t<stamp:raise ValueError('noncausal read')
            if v:events.append((t,v))
    return min((t for t,v in events),default=None),min((t for t,v in events if v==1),default=None)


def hints(edge,central):
    """Two consecutive equal edge transitions and at least one central update."""
    edge=np.asarray(edge,dtype=bool)
    central=np.asarray(central,dtype=bool)
    if edge.ndim!=1 or edge.shape!=central.shape:raise ValueError('transition clock')
    mask=np.zeros(len(edge)+1,dtype=bool)
    mask[2:]=edge[1:]&edge[:-1]&(central[1:]|central[:-1])
    return mask
