"""A retrospective board-clock discrepancy check, never consumed by the predictor."""
from .motion import check, MS, advance
import numpy as np

def bracket(left,right,stamp,old,new):
    check(all(isinstance(k,(int,np.integer)) for k in (left,right,stamp))
          and 0<left<=stamp<right and right-left<=4*MS,'feedback bracket')
    check(old.shape==new.shape==(16,2) and np.isfinite([old,new]).all(), 'feedback')
    q,v=old.T
    def arc(x):
        return np.arctan2(np.sin(x),np.cos(x))
    delta=arc(new[:,0]-q)
    alpha=(stamp-left)/(right-left)
    interp=q+delta*alpha
    velocity=v+alpha*(new[:,1]-v)
    pred=advance(q,v,stamp-left)
    step=advance(q,v,right-left)
    return pred,interp,velocity,arc(q-new[:,0]),arc(step-new[:,0]),arc(pred-interp)
