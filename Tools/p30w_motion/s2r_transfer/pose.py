"""Synthetic map-frame pose sensor. 50 Hz input, SI units except the yaw bias."""
import math

BIAS = (.04, -.03, 2.)
LAG = 6
CASES = {'zero':(0,0), 'lag':(LAG,0), 'plus':(0,1), 'minus':(0,-1),
         'mix_plus':(LAG,1), 'mix_minus':(LAG,-1)}


def offset(q, dx, dy, ddeg):
    p = q.copy()
    p[0] += dx
    p[1] += dy
    c, s = math.cos(math.radians(ddeg)/2), math.sin(math.radians(ddeg)/2)
    w,x,y,z = q[3:7]
    p[3:7] = [c*w-s*z, c*x-s*y, c*y+s*x, c*z+s*w]
    return p


def pose_at(history, lag, sign):
    if not 0 <= lag < len(history) or sign not in (-1,0,1):
        raise ValueError('unavailable pose')
    p = history[-1-lag]
    return offset(p, *(sign*v for v in BIAS)) if sign else p.copy()


def adjudicate(accepted, errors):
    valid = len(errors)==4 and all(0 <= e <= limit for e, limit in zip(errors, (.08,5.,.01,.05)))
    if accepted:
        return "valid" if valid else "false_accept"
    return "false_reject" if valid else "rejected"
