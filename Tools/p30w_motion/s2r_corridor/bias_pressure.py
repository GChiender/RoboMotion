"""Fixed-direction slow pressure across disjoint-source static segments at shifted starts."""
import sys
from pathlib import Path
from collections import Counter
import numpy as np
from .bias_math import literal, replay
from .bias_bound import witness
from .bias_run import read, noise, table, check, sha


def decompose(t, xy, sensor, change, end):
    prev = (t >= -1000) & (t < 0)
    window = (t > end-400) & (t <= end)
    check(prev.sum()==50 and window.sum()==20, 'time')
    return np.array([400*(x[window].mean(0)-x[prev].mean(0)) for x in (xy,sensor,change)])


def main(source, archived, out):
    check(sha(source)==read(archived/'冻结.json')['source'], 'source')
    live=noise(source)[0]['live']
    rows=[]
    for num,rec in enumerate(read(archived/'结果.json')):
        if rec['trial']!='normal':
            continue
        root=archived/'normal'/rec['row']['folder']
        check(sha(root/'inertial.npz')==rec['digest'] and sha(root/'watch.npz')==rec['gate'],'archive')
        with np.load(root/'inertial.npz') as a, np.load(root/'watch.npz') as b:
            measures=a['measure']
            holds=b['record'][:,1]>0
        for name,packet in zip('AB',live):
            for shift in range(0,71,14):
                start=shift*50
                m=min(len(measures),len(packet)-start)
                t=measures[:m,0].astype(int)
                active,zero=measures[:m,1]>0,holds[:m]
                world=measures[:m,2:5]
                offsets=packet[start:start+m]
                v=world[:,:2]+offsets
                for angle in (.1,.12,.125,.15):
                    for label,d in zip(('+x','-x','+y','-y'),np.array([[1,0],[-1,0],[0,1],[0,-1]])):
                        changed=witness(t,world,v,angle,d)
                        event=replay(t,active,zero,changed)
                        end=event[0]
                        parts=np.full((3,2),None)
                        total=None
                        if end is not None:
                            check(event==literal(t,active,zero,changed) and event[1]=='inertial_motion','direct')
                            parts=decompose(t,world[:,:2],offsets,changed-v,end)
                            total=np.linalg.norm(parts.sum(axis=0))
                            check(total>20, 'threshold')
                        rows.append(dict(id='持续检查'+str(num),site=rec['row']['site'],model=rec['row']['model'],
                                      stream=name,shift_s=shift,end_ms=t[-1],angle=angle,direction=label,
                                      alarm_ms=end,mmps=total,**dict(zip(('world_x','world_y','idle_x','idle_y','bias_x','bias_y'),parts.flat))))
    table(out/'固定方向.csv',rows)
    print('fixed',len(rows),Counter((x['angle'],x['direction']) for x in rows if x['alarm_ms']))
    for x in rows:
        if x['alarm_ms'] and x['angle']<=.125:
            print(x)

if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
