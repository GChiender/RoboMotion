"""Second implementation applied to indexed JPEG or to stored virtual exposures."""
from unittest.mock import patch
from pathlib import Path
import sys
import numpy as np
from s2r_visibility import jpeg
from .shadow import recognize

def edge(a,include_gray):
    h,w,_=a.shape
    n=(w+7)//8
    for x in (0,w-n):
        patch=a[:,x:x+n].astype(np.int16)
        if np.min(np.mean(patch.max(2)<45,0))>.8:return True
        if include_gray:
            ref=patch[h//2,0,0]
            if ref>=90:continue
            dark=patch.max(2)<90
            close=np.abs(patch-ref).max(2)<=4
            if np.min((dark&close).mean(0))>.8:return True
    return False

def reference(frame,old):
    return old or 2*int(edge(np.asarray(frame),True))

def check(out):
    with patch.object(jpeg,'quick',recognize),patch.object(jpeg,'outcome',reference):
        jpeg.run(out)

if __name__=='__main__':check(Path(sys.argv[1]))
