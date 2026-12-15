"""Optional veto for a view losing vertical contrast at either edge. No clock input."""
from PIL import Image
from s2r_visibility.edges import quick

def classify(frame, baseline):
    if not isinstance(frame,Image.Image) or frame.mode!='RGB' or frame.size!=(96,54):
        return 2
    prior=quick(frame,baseline)
    if prior:return prior
    pix=frame.load()
    for start in (0,84):
        flat=0
        for x in range(start,start+12):
            if all(max(abs(a-b) for a,b in zip(pix[x,y],pix[x,53-y]))<=18 for y in (6,14,22)):
                flat+=1
            elif x-start>=flat+2:
                break
        if flat>=10:return 2
    return 0
