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
