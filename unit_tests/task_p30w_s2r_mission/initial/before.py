import numpy as np
from s2r_provenance.drive import estimate as old


def estimate(values, gaps):
    v = np.atleast_2d(values)[0]
    h = np.atleast_2d(gaps)[0]
    return (old(v,h,'robust') if v.std() <= .08 else 0.), 0., np.zeros_like(values)
