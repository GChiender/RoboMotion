"""Matched equal-clip aggregates on the restored board coordinate frame."""
import sys
from pathlib import Path
import numpy as np
from s2r_contactbias.score import equal
from s2r_hipphase.plant_run import need,LEGS,read,dump
from .turn_math import ARMS,OFFSETS
from s2r_passage.ground_raw import FILES

LIMITS={k+'_'+s:b for k,b in [('hip',.02),('thigh',.02),('calf',.02),('speed',.15),('gyro',.05)]
                  for s in ('xyz' if k=='gyro' else LEGS)}
LIMITS['tilt']=1.
FIELDS=('hip','leg8','wheel','gyro','tilt','yaw','yaw_end','dv_xy','dv_z','common','left','front','diagonal')
LABELS=(*ARMS,'half55','mix55','smooth55')
GROUPS={'all':tuple(FILES),'left':('CL2','CL3'),'right':('CR1','CR2'),**{k:(k,) for k in FILES}}

def paired(a,b):
    def key(rows):return [(r['clip'],r['seed_ns']) for r in rows]
    u,v=key(a),key(b)
    need(u and u==v and len(set(u))==len(u),'unmatched windows')
    return True

def screens(r):
    vals=[float(r[k]) for k in LIMITS]
    need(np.isfinite(vals).all() and min(vals)>=0,'invalid residual')
    return all(a<=b for a,b in zip(vals,LIMITS.values()))

def aggregate(r):
    need(len(r)>0,'empty')
    met={k:equal(r,k) for k in FIELDS}
    return dict(**met,over=sum(float(x['worst'])>.02 for x in r),
                all_ok=sum(screens(x) for x in r),
                peak_hip=max(float(x['worst']) for x in r))

def main(p):
    totals=[];axes=[]
    for title,shifts in [('逐窗',OFFSETS),('制动',(-1,)),('整段',(-2,))]:
        data=read(p/(title+'.csv'))
        need(set(r['arm'] for r in data)==set(LABELS),'missing arm')
        for shift in shifts:
            rows=[r for r in data if int(r['shift'])==shift]
            for ms in ([40,120,240,480] if shift!=-2 else [-1]):
                subset=[r for r in rows if ms==-1 or int(r['ms'])==ms]
                for group,clips in GROUPS.items():
                    full=[r for r in subset if r['clip'] in clips]
                    reference=[r for r in full if r['arm']=='gap120']
                    need({r['clip'] for r in reference}==set(clips),'missing turns')
                    for arm in LABELS:
                        matched=[r for r in full if r['arm']==arm]
                        paired(reference,matched)
                        common=dict(shift=shift,cohort=group,arm=arm,ms=ms,
                                    windows=len(matched),clips=len(clips))
                        met=aggregate(matched)
                        totals.append(dict(**common,**met,
                            hip_wins=sum(float(q['hip'])<float(r['hip']) for q,r in zip(matched,reference))))
                        if group=='all':
                            for k,v in LIMITS.items():
                                axes.append(dict(**common,axis=k,limit=v,rmse=equal(matched,k),
                                      over=sum(float(r[k])>v for r in matched)))
    dump(p/'分组.csv',totals)
    dump(p/'各轴.csv',axes)
if __name__=='__main__':main(Path(sys.argv[1]))
