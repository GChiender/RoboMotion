"""Static wall masks applied to the virtual detector inputs, never to its decisions."""
from math import cos, sin, isfinite
from s2r_jointloop.sight import image as original
from s2r_jointloop.sight import F, W, H, coords


def _clear(boxes, x, y, dx, dy):
    """Slab test on a closed segment against opaque, vertically unbounded boxes."""
    for l, b, r, t, _ in boxes:
        lo, hi = 0., 1.
        for a, z, p, d in ((l, r, x, dx), (b, t, y, dy)):
            if d == 0:
                if p < a or p > z:
                    break
            else:
                u, v = (a-p)/d, (z-p)/d
                if d < 0:
                    u, v = v, u
                lo = max(lo, u)
                hi = min(hi, v)
                if hi < lo:
                    break
        else:
            return False
    return True


def visible(boxes, pose, point):
    """Planar centre return from the body origin. The FOV is handled separately."""
    if point is None:
        return False
    x, y = pose[:2]
    dx, dy = point[0]-x, point[1]-y
    return isfinite(dx) and isfinite(dy) and _clear(boxes, x, y, dx, dy)


def image(boxes, pose, point, cam, dark):
    """Render the original RGB marker, restoring background behind occluding columns."""
    frame = original(pose, point, cam, dark)
    if point is None or dark or not len(boxes):
        return frame
    sign = 1-2*cam
    forward, across = coords(pose, point)
    z = sign*forward-.30
    if z <= .10:
        return frame
    # The original PIL rectangle has inclusive integer bounds. Sample rays at
    # column centres, including a partially covered pixel at the billboard edge.
    u = W/2-sign*F*across/z
    half = F*.14/z
    start, end = max(0, int(u-half)), min(W-1, int(u+half))
    if end < start:
        return frame
    hx, hy = sign*cos(pose[2]), sign*sin(pose[2])
    x, y = pose[0]+.30*hx, pose[1]+.30*hy
    bg = None
    for j in range(start, end+1):
        right = (j+.5-W/2)*z/F
        if not _clear(boxes, x, y, hx*z+hy*right, hy*z-hx*right):
            if bg is None:
                bg = original(pose, None, cam, False)
            frame.paste(bg.crop((j, 0, j+1, H)), (j, 0))
    return frame
