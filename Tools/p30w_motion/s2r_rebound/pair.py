"""Yaw-only common-mode stimulus, offline. Time in ms relative to the trigger."""
from math import isfinite, radians

GAPS = dict(ok=None, gap=(0,1000), lost=(0,float('inf')), late=(1000,1800), tail=(1800,2400))

def pulse(mode,age,peak_deg=2.0):
    if mode not in ('jitter','drift','blind') or not (isfinite(age) and isfinite(peak_deg)):
        raise ValueError('invalid stimulus')
    angle = peak_deg*min(1.,age/1000.) if 0 <= age < 1800 else 0.
    return 0.,radians(angle)

def missing(age,pattern):
    if pattern not in GAPS or not isfinite(age):
        raise ValueError('invalid reference')
    window = GAPS[pattern]
    return window is not None and window[0] <= age < window[1]
