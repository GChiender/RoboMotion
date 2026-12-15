from contextlib import nullcontext
import numpy as np
from s2r_jointloop import land
from s2r_drift import watch

def rays():
    return land.SLOPES.copy()

def clipped(z):
    return z.copy()

def camera():
    return nullcontext()
