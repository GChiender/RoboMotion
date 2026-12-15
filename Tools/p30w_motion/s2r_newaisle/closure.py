"""Compare independently scored arms. Never replace an inconclusive arm by a passing one."""
from math import dist,atan2,degrees,isfinite,remainder,tau
import re
from .design import ARMS,IDS,require
FIELDS=dict(complete=1,qualified=1,panels=3,approvals=3,unknown=0,restarts=1,docked=1,passed=1,denied=0,
            alarm_signed=0,stopped500=1,zero_overlap=1,device=0)
QUANTITIES=['body_overlap_ms','cmd_overlap_ms','body_lead_ms','cmd_lead_ms','wall_m','gap_mm','home_mm']

def pose(state,goal,heading):
    x,y,z,w,a,b,c=state[:7]
    require(all(isfinite(v) for v in (x,y,z,w,a,b,c,*goal,heading)) and
        abs(w*w+a*a+b*b+c*c-1)<1.e-5,'body orientation')
    yaw=atan2(2*(w*c+a*b),1-2*(b*b+c*c))
    return 1000*dist([x,y],goal),degrees(remainder(yaw-heading,tau))

def accepts(r):
    for key in [*FIELDS,'signed','steps']:
        require(type(r.get(key)) is int and r[key]>=0,'wrong count '+key)
    require(r['device']==0,'offline only')
    for k in QUANTITIES:
        v=r[k]
        if v is not None:require(type(v) in (int,float) and isfinite(v) and ('overlap' not in k or v>=0),'bad metric')
    return (all(r[k]==v for k,v in FIELDS.items()) and r['signed']==r['steps']>0 and r['reason']=='complete'
        and all(r[k] is not None for k in QUANTITIES) and r['body_lead_ms']>=500 and r['cmd_lead_ms']>=500
        and r['body_overlap_ms']==r['cmd_overlap_ms']==0 and r['wall_m']>0 and r['gap_mm']>0 and r['home_mm']>=0)

def merge(rows):
    require(tuple(r['arm'] for r in rows)==ARMS,'expected three ordered arms')
    base=rows[0]
    require(base['site'] in IDS and base['mode'] in ('gpt','hybrid'),'job identity')
    for k in ('site','mode','shape_sha256','design','tasks','route_sha'):
        require(all(r[k]==base[k] for r in rows),'unmatched '+k)
    for k in ('shape_sha256','design','trace','route_sha','tasks'):
        require(all(re.fullmatch('[0-9a-f]{64}',r[k]) for r in rows),'hash '+k)
    require(len({r['trace'] for r in rows})==3,'reused dynamics')
    failed=[r['arm'] for r in rows if not accepts(r)]
    return dict(site=base['site'],mode=base['mode'],approved=int(not failed),
        rejected='|'.join(failed) if failed else 'none',shape_sha256=base['shape_sha256'],
        design=base['design'],tasks=base['tasks'],route_sha=base['route_sha'],
        base=rows[0]['trace'],candidate=rows[1]['trace'],stress=rows[2]['trace'])

def bound(task,index,point):
    return task[0]==index-1 and task[3] is True and dist(task[1],point)<=1e-12
