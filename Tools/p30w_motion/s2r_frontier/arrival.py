"""Audit uncertainty-aware arrival decisions against the independent simulator state."""
import math,sys
from pathlib import Path
import numpy as np
from s2r_mission.branch import sim,m,require,read,csv_out

def compare(error_mm,pad_mm,angle,pad_deg):
    if not all(math.isfinite(z) and z>=0 for z in [error_mm,pad_mm,angle,pad_deg]):raise ValueError('missing estimate')
    return 80-error_mm-pad_mm,5-angle-pad_deg

def run(root,out):
    rows=[]
    for part in ['历史','新图']:
        for rec in read(root/(part+'核验')/'任务.csv'):
            f=root/rec['path']
            require(m.sha(f)==rec['trace'],'trace')
            review=m.load(f.with_name('review.json'))
            with np.load(f) as z:
                q=np.vstack([z['warm'][-1,:7],z['plant'][:,:7]])
            for entry in review['geometry']:
                at=entry['ms'];r=entry['result'];goal=entry['goal']
                x,y=r['xy_m'];age=r['age_ms']
                require(at%20==0 and at>=age==100 and r['conflict'] is False,'frame timing')
                dist=math.dist(goal[:2],(x,y))*1000
                angle=abs(math.degrees(math.remainder(goal[2]-r['yaw_rad'],math.tau)))
                pad=r['position_pad_m']*1000
                angle_pad=r['yaw_pad_deg']
                spare,space=compare(dist,pad,angle,angle_pad)
                require(abs(dist-1000*r['error_m'])<1.e-7 and abs(angle-r['error_deg'])<1.e-7 and
                        (spare>=0 and space>=0)==r['allow'],'wrong margin')
                event=dict(part=part,site=rec['site'],model=rec['model'],method=rec['method'],
                    read_ms=at,sample_ms=at-age,allowed=int(r['allow']),mm=dist,pad_mm=pad,spare_mm=spare,
                    deg=angle,pad_deg=angle_pad,spare_deg=space)
                for label,j in [('frame',(at-age)//20),('decision',at//20),('tail',-1)]:
                    if label=='tail' and r['allow']:
                        event[label+'_deg']=event[label+'_mm']=None
                        continue
                    event[label+'_deg']=abs(math.degrees(math.remainder(goal[2]-sim.gc.heading(q[j]),math.tau)))
                    event[label+'_mm']=1000*math.dist(q[j,:2],goal[:2])
                rows.append(event)
    csv_out(out,rows)
    print('geometry decisions',len(rows),'blocked',sum(1-r['allowed'] for r in rows))
    for r in rows:
        if r['part']=='新图' and r['method']=='sync100' and not r['allowed']:print(r)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
