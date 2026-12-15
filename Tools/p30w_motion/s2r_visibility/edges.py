"""A passive abstention check. Inputs are an RGB frame and the existing perception code."""
import numpy as np
from PIL import Image

def outcome(frame, baseline):
    if type(baseline) is not int or baseline not in (0,1,2):
        return 2
    if baseline:
        return baseline
    if not isinstance(frame,Image.Image) or frame.mode!='RGB' or min(frame.size)<8:
        return 2
    w,h=frame.size
    k=(w+7)//8
    for start in (0,w-k):
        patch=frame.crop((start,0,start+k,h))
        if patch.getextrema()[0][0]>=45:
            continue
        dark=(np.asarray(patch)<45).all(axis=2)
        if (dark.sum(axis=0)*5>4*h).all():
            return 2
    return 0

def veto(code, row):
    return type(code) is not int or code!=0 or row.get('alarm') is not False

def quick(frame,baseline):
    """A single disqualifying column per side suffices to rule out an obscured border."""
    if (type(baseline) is not int or baseline!=0 or not isinstance(frame,Image.Image)
        or min(frame.size)<8 or frame.mode!='RGB'):
        return outcome(frame,baseline)
    w,h=frame.size
    k=(w+7)//8
    for x in [k-1,w-k]:
        col=np.asarray(frame.crop((x,0,x+1,h)))[:,0,:]
        if (col<45).all(axis=1).sum()*5>h*4:
            return outcome(frame,baseline)
    return 0
