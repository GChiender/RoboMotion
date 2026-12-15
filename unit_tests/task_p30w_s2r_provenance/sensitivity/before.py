import numpy as np
def metric(x):
    return np.linalg.norm(x,axis=1), np.full(len(x), -1.)
def first(ok, err, avg, threshold):
    return None,None
def classify(t, onset, earliest, resume):
    return 'miss'
def local(q, digits, frozen):
    return q.copy()
