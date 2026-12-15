import numpy as np
def estimate(yaw,session,effective):
    return np.r_[np.mean(effective,axis=0),np.zeros(4)]
def region(t,start,end,ms):
    return slice(*t.searchsorted([start,end]))
def rotate(pair):
    return np.eye(3)
def floor_gravity(q,g):
    return np.array([0,0,-1])
