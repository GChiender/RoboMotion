"""RGB-only synthetic paint ablation. Suppressed colors are not evidence of a clear route."""
from s2r_crossing.vision import Observer,crop

class MaskObserver(Observer):
    def sample(self,t_ms,rgb):
        roi=crop(rgb)
        r,g,b=roi.transpose(2,0,1)
        cyan=(g-r>=90)&(b-r>=90)&(g>=110)&(b>=110)
        image=rgb.copy()
        image[36:60][cyan]=self.ref[cyan]
        return super().sample(t_ms,image)

def index(t):
    if type(t) is not int or t<20:raise ValueError('pose not available')
    return t//20-1

def arrival(t):
    if type(t) is not int or t<0:raise ValueError('invalid stamp')
    return ((t+99)//20)*20
