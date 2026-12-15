"""Real-frame forensic measurements only, with paired synthetic occlusions."""
import hashlib
import cv2
import numpy as np
from s2r_scenecam.edge_eval import diagnose


ARMS = [('black', 'both')] + [(kind, edge) for kind in ('gray', 'stripe', 'partial', 'ramp')
                              for edge in ('l', 'r')]


def reduce_bgr(image):
    if image is None or image.shape != (720, 1280, 3) or image.dtype != np.uint8:
        raise ValueError('original JPEG resolution or dtype')
    bgr = cv2.resize(image, (96, 54), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)


def texture(y):
    """Mean absolute luma step over all horizontal and vertical neighbor pairs."""
    dx = abs(np.diff(y, axis=1))
    dy = abs(np.diff(y, axis=0))
    return round(float(dx.sum() + dy.sum()) / (dx.size + dy.size), 5)


def inspect(rgb):
    z = diagnose(rgb)
    r, g, b = rgb.astype(np.int32).transpose(2, 0, 1)
    y = (77*r + 150*g + 29*b + 128) // 256
    red = int(((r > 165) & (g < 94) & (b < 94)).sum())
    count = int((r >= 45).sum())
    if z['raw'] != (2 if count < 1728 else int(red >= 9)):
        raise ValueError('raw vote mismatch')
    z.update(rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(), red=red, r45=count,
             dark=int((rgb < 45).all(axis=2).sum()), texture=texture(y))
    for side, band in [('l', slice(0, 12)), ('r', slice(84, 96))]:
        x = rgb[:, band].astype(np.int16)
        amp = np.ptp(x, axis=0).max(axis=1)
        z['same_'+side] = int((amp == 0).sum())
        z['dark_min_'+side] = int((x < 45).all(axis=2).sum(axis=0).min())
        z['texture_'+side] = texture(y[:, band])
        z['y50_'+side] = float(np.median(y[:, band]))
    z['y05'], z['y50'], z['y95'] = np.percentile(y, (5, 50, 95)).tolist()
    return z


def alter(rgb, kind, side):
    if (kind, side) not in ARMS:
        raise ValueError('unregistered overlay')
    if kind == 'black':
        return np.zeros_like(rgb)
    width = 8 if kind == 'partial' else 12
    band = slice(0, width) if side == 'l' else slice(96-width, 96)
    im = rgb.copy()
    # Values are gray. No red pixels are introduced by any intervention.
    iy = np.arange(54)[:, None, None]
    if kind == 'stripe':
        im[:, band] = 72 + (iy // 3 % 2) * 128
    elif kind == 'ramp':
        im[:, band] = 60 + (iy * 150 // 53)
    else:
        im[:, band] = 128
    return im


def runs(rows):
    """Signal runs with no interpolation between board timestamps."""
    out = []
    for row in rows:
        if row['reason'] == 'clear':
            continue
        fields = ('event', 'camera', 'reason')
        seq, t = row['seq'], row['board_ns']
        if (out and all(out[-1][k] == row[k] for k in fields)
                and seq == out[-1]['last_seq'] + 1 and 0 < t-out[-1]['last_ns'] <= 150_000_000):
            z = out[-1]
            z.update(n=z['n']+1, last_seq=seq, last_ns=t, span_ms=(t-z['first_ns'])/1e6)
        else:
            out.append(dict(**{k: row[k] for k in fields}, first_seq=seq, last_seq=seq,
                            first_ns=t, last_ns=t, n=1, span_ms=0))
    return out


def transitions(pairs):
    """Cross-tabulate the injected image against the unmodified image's vote."""
    z = dict(n=len(pairs))
    for i in range(3):
        part = [row for base, row in pairs if base == i]
        z[f'base{i}'] = len(part)
        for j in range(3):
            z[f'n{i}{j}'] = sum(r['vote'] == j for r in part)
        z[f'base{i}_full2'] = sum(r['offline'] == 2 for r in part)
    for reason in ['raw2', 'quick', 'six', 'alarm', 'clear']:
        z[reason] = sum(r['reason'] == reason for _, r in pairs)
        z['base0_'+reason] = sum(i == 0 and r['reason'] == reason for i, r in pairs)
    return z
