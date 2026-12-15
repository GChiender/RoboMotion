"""Recompute motor feedback timing from original C and D capture bytes only."""
from collections import defaultdict
import json,sys
from pathlib import Path
import numpy as np
from s2r_driveclock.steps import detect as velocity
from s2r_driveclock.spec import write
from .echo import detect,readout,MS
from .echo_source import BLOCKS,catalogue,packets,cut,pinned,require

def sample(t,x,a,b,scale,event,start):
    u0=a[2]+3*a[1]
    u1=b[2]+3*b[1]
    direction=np.sign(b[1]-a[1])
    require(np.sign(u1-u0)==direction and abs(b[1]-a[1])>=.5,'impulse sign')
    speed=x[:,1]
    effort=x[:,2]
    z=readout(speed,effort,scale,u0,u1)
    i=t.searchsorted(start)
    raw=(effort-np.median(effort[i-3:i]))/(scale*(u1-u0))
    status,previous,first,confirm,old,stable=detect(t,z,start)
    raw_edge=detect(t,raw,start)
    vel=velocity(t,speed,start,direction,10)
    row=dict(status=status,pre_ok=int(old),two_levels=int(stable),prior_ns=previous,first_ns=first,confirm_ns=confirm,
        effort_ns=raw_edge[2],effort_status=raw_edge[0],dq_ns=None if vel is None else round(vel[1]*MS),
        lower_ns=detect(t,z,start,.25)[2],upper_ns=detect(t,z,start,.75)[2])
    if event==start:
        k=t.searchsorted(start+first) if first is not None else None
        seen=velocity(t,speed,start,direction,16)
        row.update(phase_ns=int(t[i]-start),feedback_index=None if k is None else int(k-i+1),
            speed_old=float(a[1]),speed_new=float(b[1]),ff_old=float(a[2]),ff_new=float(b[2]),
            delta_u=float(u1-u0),direction=int(direction),
            dq16_ns=None if seen is None else round(seen[1]*MS),r_old=float(z[i-1]),
            r_cross=None if k is None else float(z[k]),r_confirm=None if k is None else float(z[k+1]),
            effort_old=float(effort[i-1]),effort_cross=None if k is None else float(effort[k]),
            dq_old=float(speed[i-1]),dq_cross=None if k is None else float(speed[k]))
    return row

def collect():
    scale,hashes,sources=pinned()
    roster,prev=catalogue()
    values=[]
    counts={}
    for label in BLOCKS:
        data=packets(label,hashes,sources)
        counts[label]={k:len(v[0]) for k,v in data.items()}
        for key,ref in roster.items():
            clip,event,axis=key
            if clip.startswith('D')!=(label=='D'):continue
            t,x,a,b,tag=cut(data,event,axis)
            positive=sample(t,x,a,b,scale,event,event)
            neg=sample(t,x,a,b,scale,event,event-10*MS)
            ns=None if ref['real_ms']=='' else round(float(ref['real_ms'])*MS)
            require(ns==positive['dq16_ns'] and int(ref['null'])==int(neg['dq_ns'] is not None),'frozen speed')
            if label=='C':
                require(float(prev[key]['delta'])==b[1]-a[1] and int(prev[key]['early'])==int(positive['dq_ns'] is not None),'C event')
            row=dict(session=label,clip=clip,axis=axis,event_ns=event,**tag,**positive)
            row.update({'null_'+k:v for k,v in neg.items()})
            values.append(row)
        print(label,counts[label],len(values),flush=True)
    return values,scale,sources,counts

def median(vals):
    return float(np.median(vals)) if vals else None

def timing(rows):
    t=[r['first_ns'] for r in rows if r['first_ns']!=None]
    ok=[r for r in rows if r['first_ns']!=None]
    paired=[r for r in ok if r['dq_ns']!=None]
    result=dict(events=len(rows),timestamps=len(set(r['event_ns'] for r in rows)),
        phase_p50_ns=median([r['phase_ns'] for r in rows]),hit=len(t),preactive=sum(r['status']=='preactive' for r in rows),
        missing=sum(r['status']=='missing' for r in rows),pre_ok=sum(r['pre_ok'] for r in rows),
        two_levels=sum(r['two_levels'] for r in rows),prior_p50_ns=median([r['prior_ns'] for r in ok]),
        p50_ns=median(t),confirm_p50_ns=median([r['confirm_ns'] for r in ok]),
        p10_ns=float(np.percentile(t,10)) if t else None,p90_ns=float(np.percentile(t,90)) if t else None,
        feedback_index_p50=median([r['feedback_index'] for r in ok]),
        paired=len(paired),dq_before=sum(r['dq_ns']<r['first_ns'] for r in paired),
        same_packet=sum(r['dq_ns']==r['first_ns'] for r in paired),dq_after=sum(r['dq_ns']>r['first_ns'] for r in paired),
        host_gap=sum(r['host_gap'] for r in rows),nonzero_heart=sum(r['feedback_heart_nonzero'] for r in rows),
        null_levels=sum(r['null_two_levels'] for r in rows))
    for key in ('effort','dq','lower','upper','null_first','null_effort','null_dq','dq16'):
        values=[r[key+'_ns'] for r in rows if r[key+'_ns'] is not None]
        result[key+'_hits']=len(values)
        result[key+'_p50_ns']=median(values)
    return result

def by(rows,*names):
    d=defaultdict(list)
    for row in rows:d[tuple(row[k] for k in names)].append(row)
    return [dict(zip(names,key),**timing(group)) for key,group in sorted(d.items())]

def main(dest):
    rows,scale,sources,counts=collect()
    for r in rows:r['phase_bin']=int(r['phase_ns']//500_000)
    summary=by(rows,'session')
    dest.mkdir(exist_ok=False)
    for k,items in [('来源',sources),('逐项',rows),('逐轴',by(rows,'session','axis')),
        ('逐段',by(rows,'session','clip')),('逐相位',by(rows,'session','phase_bin')),
        ('逐方向',by(rows,'session','axis','direction'))]:
        write(dest,k,items)
    doc=dict(session_type='development',device_control=False,hardware_delay_verified=False,
             scale=scale,packets=counts,summary=summary)
    (dest/'摘要.json').write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    print(summary)

if __name__=='__main__':main(Path(sys.argv[1]))
