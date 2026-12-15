"""Only veto, never clear. A near-neutral flat edge is a separate visibility condition."""
import numpy as np
from s2r_visibility.edges import quick

def recognize(im,old):
    initial=quick(im,old)
    if initial:return initial
    w,h=im.size
    n=(w+7)//8
    for x in (0,w-n):
        col=im.crop((x,0,x+1,h))
        if col.getextrema()[0][0]>=90:continue
        ref=int(col.getpixel((0,h//2))[0])
        if not 0<=ref<90:continue
        if sum(col.getchannel('R').histogram()[max(0,ref-4):min(90,ref+5)])*5<=4*h:continue
        patch=np.asarray(im.crop((x,0,x+n,h)))
        if (((patch>=max(0,ref-4))&(patch<min(90,ref+5))).all(axis=2).sum(axis=0)*5>4*h).all():
            return 2
    return 0
