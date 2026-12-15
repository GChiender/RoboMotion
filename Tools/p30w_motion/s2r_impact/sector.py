"""Extra forward field for the synthesized range sensor, never a positive movement authority."""
from . import entry
from s2r_jointloop.sight import coords
clear=entry.clear
def visible(pose,point):
    if not clear('prior',pose,point):return False
    if point is None:return True
    x,y=coords(pose,point)
    return not (.64<=round(x,2)<=1.90 and abs(round(y,2))<=1.10)
