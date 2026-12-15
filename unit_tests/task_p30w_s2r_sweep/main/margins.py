"""Independent audit of the simulated arrival checks from the published evidence."""
from pathlib import Path
import sys,math
import numpy as np
from s2r_sweep.verdict import read,require,sha,load,yaw,save

def inspect(root):
    found=[]
    for name in ('原带','宽带'):
        for r in read(root/(name+'核验')/'任务.csv'):
            f=root/r['source']
            require(sha(f)==r['trace'],'trace')
            log=load(f.with_name('review.json'))
            if r['reason']=='complete':
                require(all(it['result']['allow'] for it in log['geometry']),'unaccounted denial')
                continue
            it=log['geometry'][-1]
            v=it['result']
            t=it['ms'];i=t//20
            event,=[e for e in log['events'] if e['ms']==t]
            step=event['requested']
            station,xy,h,inspect=log['tasks'][step]
            require(r['reason']=='geometry_outside_arrival' and not v['allow'] and v['reason']=='outside_arrival'
                and it['goal']==[*xy,h] and v['age_ms']==100,'different arrival')
            with np.load(f) as z:
                q=np.vstack([z['warm'][-1,:7],z['plant'][:,:7]])
                cmd=z['command']
            j=int(np.flatnonzero(np.any(np.abs(cmd[:i])>1e-10,axis=1))[-1])+1
            error=lambda theta:math.degrees(math.remainder(h-float(theta),math.tau))
            yaw_margin=5.-v['error_deg']-v['yaw_pad_deg']
            xy_margin=1000*(.08-v['error_m']-v['position_pad_m'])
            require(min(yaw_margin,xy_margin)<0 and abs(abs(error(v['yaw_rad']))-v['error_deg'])<1e-7
                and abs(math.dist(v['xy_m'],xy)-v['error_m'])<1e-8,'limits')
            found.append(dict(site=r['site'],kind=r['kind'],plan=r['plan'],step=step+1,signed=r['signed'],
              decision_ms=t,zero_ms=j*20,goal_x=xy[0],goal_y=xy[1],goal_deg=math.degrees(h),
              error_mm=v['error_m']*1000,pad_mm=v['position_pad_m']*1000,margin_mm=xy_margin,
              error_deg=v['error_deg'],pad_deg=v['yaw_pad_deg'],margin_deg=yaw_margin,
              zero_deg=error(yaw(q[j])),physical_deg=error(yaw(q[i])),physical_mm=math.dist(xy,q[i,:2])*1000,
              trace=r['trace']))
    require(len(found)==10,'denial count')
    return found

if __name__=='__main__':
    rows=inspect(Path(sys.argv[1]))
    save(Path(sys.argv[2]),'到点复核',rows)
    for r in rows:
        print(r['site'],r['kind'],r['step'],*(round(r[k],3) for k in ('margin_mm','margin_deg','zero_deg','physical_deg')))
