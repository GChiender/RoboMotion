"""Offline station sign inspection. Only the renderer sees the simulated sign's state."""
from hashlib import sha256

import numpy as np

from .optic_camera import render



def _bars(mask, white, vertical):
    # The isolated square beacons on a horizontal panel have disjoint column spans.
    edges = np.flatnonzero(np.diff(np.r_[False,mask.any(axis=0),False]))
    count = 0
    for a,b in edges.reshape(-1,2):
        cols = slice(a,b)
        yy = np.flatnonzero(mask[:,cols].any(axis=1))
        rows = slice(yy[0],yy[-1]+1)
        width, height = cols.stop-cols.start, rows.stop-rows.start
        if min(width, height)<10 or not .50 <= width/height <= 1.65:
            continue
        if rows.start==0 or cols.start==0 or rows.stop==108 or cols.stop==192:
            continue
        inside = mask[rows,cols]
        if not .51 < inside.mean() < .975:
            continue
        # Require a white inner bar, consistent with the colour and surrounded on all sides.
        if min(inside[:2].mean(),inside[-2:].mean(),inside[:,:2].mean(),inside[:,-2:].mean())<.38:
            continue
        i,j = np.nonzero(white[rows,cols])
        if len(i)<.045*inside.size or len(i)>.26*inside.size:
            continue
        if abs((j.mean()+.5)/width-.5)>.15 or abs((i.mean()+.5)/height-.5)>.15:
            continue
        dy,dx = i.std()/height,j.std()/width
        long,short = (dy,dx) if vertical else (dx,dy)
        if .105 < long < .26 and short < .102 and long > 1.65*short:
            count += int(inside.sum())
    return count


def read_rgb(image):
    """Single-input detector. Invalid, ambiguous and out-of-view readings fail closed."""
    if not isinstance(image,np.ndarray) or image.shape!=(108,192,3) or image.dtype!=np.uint8:
        return dict(reading='unknown',pixels=0)
    r,g,b = image.astype(np.int16).transpose(2,0,1)
    white = (r>=95)&(g>=95)&(b>=95)&(np.maximum(abs(r-g),abs(g-b))<56)
    green = _bars((g>85)&(g-r>60)&(g-b>48),white,True)
    red = _bars((r>85)&(r-g>60)&(r-b>48),white,False)
    state = ('open' if green else 'closed') if bool(green)!=bool(red) else 'unknown'
    return dict(reading=state,pixels=green+red)


def observe(geometry, normal_leg, pose, signal):
    image=render(geometry,normal_leg,pose,signal)
    return dict(read_rgb(image),sha256=sha256(image.tobytes()).hexdigest())
