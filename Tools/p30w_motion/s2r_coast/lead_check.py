"""Recheck compact time-series without opening the raw simulator tree."""
import csv
import json
from pathlib import Path
import sys

import numpy as np


def require(ok,why):
    if not ok:
        raise ValueError(why)


def load(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def verify_series(r,a):
    t,x,y,yaw,px,py,live,occupied,raw,stamp,clear,blocked,age,hold,permit,enable,vx,vy,omega,speed,spin,quiet=a.T
    require(np.isfinite(a).all() and np.array_equal(t,np.arange(len(t))*20) and
            t[-1]+20==int(r['horizon_ms']) and (enable<=permit).all(),'clock or authority')
    require(((t>=stamp)&(t-stamp<=100)&(age>=0)&(age<=230)).all(),'freshness')
    require((occupied>=0).all() and (occupied<=20).all() and occupied.sum()==float(r['occupied_ms'])
            and occupied@permit==float(r['upper_ms']) and occupied@enable==float(r['overlap_ms']),
            'overlap integrity')
    cmd=(vx!=0)|(vy!=0)|(omega!=0)
    stopped=(speed<=.01)&(spin<=.05)&~cmd&(enable==0)
    require(np.array_equal(quiet,stopped),'stillness')
    entry=float(r['entry_ms'])
    require(t[np.flatnonzero(occupied)[0]]==20*(entry//20),'entry timestamp')
    still=stopped[int(entry//20)-25:int(np.ceil(entry/20))].all()
    require(still==bool(int(r['quiet_before'])),'entry margin')
    alarm=t[np.flatnonzero((t>=int(r['onset_ms'])) & ((clear==0)|(blocked==1)))[0]]
    require(alarm==int(r['alarm_ms']) and entry-alarm==float(r['lead_ms']),'lead')
    if r['review_ms']:
        i=int(r['review_ms'])//20
        require(not enable[i:].any() and not cmd[i:].any() and
                t[i]-t[np.flatnonzero(hold)[0]]==8000,'hold timeout')
    if r['passed']=='1':
        require(r['profile']!='original' and r['complete_window']=='1' and still and
                occupied@(enable+permit)==0 and r['reason']=='timeline' and
                float(r['resume_after_exit_ms'])>=2000 and float(r['gap_mm'])>0,'short acceptance')
        i=int(r['resume_ms'])//20
        require(enable[i] and np.hypot(x[i+50]-x[i],y[i+50]-y[i])>=.02,'movement')


def verify(root):
    old=load(root/'旧例.csv')
    short=load(root/'短窗.csv')
    plan=json.loads((root/'冻结.json').read_text())
    stats=json.loads((root/'统计.json').read_text())
    cases=[json.loads(line) for line in (root/'事件.jsonl').read_text().splitlines()]
    require(len(old)==64 and len(short)==128 and len(cases)==128 and
            len({(r['site'],r['direction']) for r in old})==64, 'count')
    require([j['trial'] for j in plan['jobs']]==[r['trial'] for r in short]==[r['trial'] for r in cases],
            'trial identity')
    require(all(r['inside_at_appearance']==r['first_frame_inside']=='1' and
                float(r['first_entry_ms'])==int(r['onset_ms']) and float(r['lead_ms'])<0 and
                float(r['second_overlap_ms'])==0 and r['chosen']=='0' for r in old),'original labels')
    with np.load(root/'时序.npz',allow_pickle=False) as z:
        require(len(z.files)==129 and len(z['columns'])==22,'schema')
        for r in short:
            verify_series(r,z[r['trial']])
    for name,group in [('fixed_main',[r for r in short if r['profile']=='fixed' and r['onset_ms']=='8104']),
                       ('fixed_phase',[r for r in short if r['profile']=='fixed' and r['onset_ms']!='8104']),
                       ('ramp',[r for r in short if r['profile']=='ramp'])]:
        require(len(group)==stats[name]['n'] and sum(int(r['passed']) for r in group)==stats[name]['passed']
                and sum(int(r['quiet_before']) for r in group)==stats[name]['still'],'aggregate')
    return len(old),len(short),sum(int(r['passed']) for r in short)


if __name__=='__main__':
    print(verify(Path(sys.argv[1])))
