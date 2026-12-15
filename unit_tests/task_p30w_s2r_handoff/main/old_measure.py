"""Initial reference uses sampled speed alone."""
import numpy as np


def settled(v,w):
    return np.asarray(v)<=.01
