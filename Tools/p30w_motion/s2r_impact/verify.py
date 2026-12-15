"""Refuse missing runs, unpaired routes, unstamped rows or a different authorization outcome."""
from collections import defaultdict
from statistics import median
from pathlib import Path
import sys
from s2r_mission.branch import read,csv_out
from s2r_rgb.inputs import require,sha

def key(row):
    return row['site'],row['kind'],row['arm'],row['version']

def accepted(r):
    import math
    if (int(r['strict'])!=1 or float(r['overlap_ms'])!=0 or int(r['missed']) or int(r['empty_stop'])):return False
    if r['gap_mm'] and not (math.isfinite(float(r['gap_mm'])) and float(r['gap_mm'])>0):return False
    n=int(r['episodes'])
    if int(r['target']) and n<2:return False
    if n:return bool(r['gap_mm']) and int(r['stopped'])==int(r['restarts'])==1
    return True

def derive(src):
    rows=read(src/'任务.csv')
    ids={key(r) for r in rows}
    require(len(rows)==len(ids)==256,'coverage')
    ticks=defaultdict(list); signed=defaultdict(int);steps=defaultdict(int)
    for row in read(src/'时序.csv'):ticks[key(row)].append(row)
    for row in read(src/'点检.csv'):signed[key(row)]+=int(row['signed'])
    for row in read(src/'回执.csv'):steps[key(row)]+=1
    groups=defaultdict(list)
    for r in rows:
        k=key(r)
        data=ticks[k]
        require(len(data)==260 and [int(z['t']) for z in data]==list(range(int(r['start_ms']),int(r['start_ms'])+5200,20)),
            'time')
        require(sum(float(z['overlap_ms']) for z in data)==float(r['overlap_ms'])
            and sum(int(z['occupied'])*int(z['permit'])*20 for z in data)==int(r['coarse_ms'])
            and all(float(z['request'])==0 or int(z['permit']) for z in data),'permit proof')
        require(signed[k]==int(r['signed']) and steps[k]==int(r['steps']) and int(accepted(r))==int(r['clean']),str(k))
        groups[(r['kind'],r['physics'],r['arm'])].append(r)
    require(len(groups)==32 and all(len(v)==8 and len({x['site'] for x in v})==8 for v in groups.values()),'groups')
    out=[]
    for (kind,model,arm),v in sorted(groups.items()):
        row=dict(kind=kind,physics=model,arm=arm,total=len(v))
        for j in ('strict','clean','episodes','missed','empty_stop','signed','over60'):
            row[j]=sum(int(x[j]) for x in v)
        row.update(overlap_cases=sum(float(x['overlap_ms'])>0 for x in v),
             conflicts=sum(bool(x['gap_mm']) and float(x['gap_mm'])<=0 for x in v),
             worst_gap_mm=min([float(x['gap_mm']) for x in v if x['gap_mm']] or [None]),
             hours=sum(int(x['end_ms']) for x in v)/3600000.)
        row.update(extra_per_hour=row['empty_stop']/row['hours'])
        for j in ('overlap_ms','delay_ms','center_mm','corner_mm','post_mm','after_deny_ms','gap_mm','speed_mps','tilt_deg','end_ms'):
            col=[float(x[j]) for x in v if x[j]]
            row[j]=median(col) if col else None
        out.append(row)
    return out

if __name__=='__main__':
    src=Path(sys.argv[1])
    csv_out(src/'分组.csv',derive(src))
