from math import cos,sin,isfinite

LIMITS={'fast':.12,'mid':.10,'slow':.08}

def apply(key,xy,goal,h,cmd):
    if key not in LIMITS or len(cmd)!=3 or not all(map(isfinite,(*xy[:2],*goal,h,*cmd))):raise ValueError('inputs')
    along=(goal[0]-xy[0])*cos(h)+(goal[1]-xy[1])*sin(h)
    u=list(cmd)
    if 0.<along<.18:
        w=min(1.,(.18-along)/.12)
        u[0]=min(cmd[0],.15+w*(LIMITS[key]-.15))
    return u
