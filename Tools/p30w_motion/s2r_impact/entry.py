"""Offline motion and simulated range inputs. No scene truth at the controller."""
from math import hypot,isfinite
from s2r_jointloop import sight

CAP={'prior':None,'wide':None,'mid':.15,'slow':.10,'creep':.06}
def limit(arm,pose,start,cmd):
    if arm not in CAP or len(cmd)!=3 or not all(isfinite(x) for x in (*pose[:2],*start,*cmd)):
        raise ValueError('command')
    cap=CAP[arm]
    if cap is None or tuple(start)!=(1.2,4.) or hypot(pose[0]-1.2,pose[1]-4.)>.4+1e-12:
        return cmd
    norm=hypot(*cmd[:2])
    if norm<=cap:return cmd
    k=cap/norm
    return [cmd[0]*k,cmd[1]*k,cmd[2]]

def clear(arm,pose,point):
    if arm not in CAP or not all(map(isfinite,pose)):return False
    if point is None:return True
    if not all(map(isfinite,point)):return False
    x,y=sight.coords(pose,point)
    return not(-.40<=round(x,2)<=1.90 and abs(round(y,2))<=(.84 if arm=='prior' else 1.10))
