"""Exploratory common-stratum standardisation. No model update."""
from collections import defaultdict
import math,sys
from pathlib import Path
from statistics import mean
from .echo_source import read,WHEELS,require
from s2r_driveclock.spec import write

def matched(data,effort=False):
    groups=defaultdict(lambda:{-1:[],1:[]})
    for r in data:
        key=(r['axis'],r['clip'],math.floor(float(r['dq_old'])/2),math.floor(abs(float(r['delta_u']))/1.5))
        if effort:key+= (math.floor(float(r['effort_old'])),)
        groups[key][int(r['direction'])].append(int(r['two_levels']))
    common=[(min(len(g[-1]),len(g[1])),g) for g in groups.values() if g[-1] and g[1]]
    weight=sum(k for k,_ in common)
    out=dict(strata=len(groups),common=len(common),weight=weight)
    for name,sign in [('minus',-1),('plus',1)]:
        out[name+'_events']=sum(len(g[sign]) for g in groups.values())
        out[name+'_n']=sum(len(g[sign]) for k,g in common)
        out[name+'_rate']=sum(k*mean(g[sign]) for k,g in common)/weight if weight else None
    return out

def check(dest):
    rows=read(dest/'逐项.csv')
    require(len(rows)==len({(r['axis'],r['event_ns']) for r in rows})==6363,'event uniqueness')
    out=[]
    for lab in ('C','D'):
        for axis in WHEELS:
            cell=[x for x in rows if x['session']==lab and x['axis']==axis]
            for extra in (False,True):
                out.append(dict(session=lab,axis=axis,include_effort=int(extra),**matched(cell,extra)))
    write(dest,'方向分层',out)

if __name__=='__main__':check(Path(sys.argv[1]))
