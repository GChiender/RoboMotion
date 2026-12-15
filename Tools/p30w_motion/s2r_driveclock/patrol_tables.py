"""Recompute all paired tables from the compact station and optical evidence."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from s2r_waitstation.scene import HERE,require,sha
from s2r_scenecam.edge_eval import diagnose
from .patrol import BASE,SHIFT
from .patrol_evidence import COLUMNS,SITES,COUNTS,MEASURE,export,freeze,serialize
from .patrol_metrics import window,delta

ARMS=['baseline','pressure']
STOP_FIELDS=['approved','at_ms','decision_ms','accepted_ms','delay_photo_ms','delay_total_ms',
    'delay_ms','receipt_mm','receipt_deg','unsettled','drift_mm','peak_sample_mps','peak_yaw_rad_s',
    'peak_physics_mps','peak_omega_rad_s']


def paired(before,after,keys):
    out={}
    for key in keys:
        a,b=before.get(key),after.get(key)
        out[key+'_0']=a
        out[key+'_5_5']=b
        out[key+'_delta']=delta(a,b)
    return out


def station(record):
    event=record['event']
    measured=record['measurement']
    values=np.asarray(record['samples'])
    scores=window(values)
    require(event['at_ms']==values[0,0] and event['decision_ms']==values[-1,0]
            and event['delay_ms']==1400 and measured['ticks']==measured['permit_ticks']==measured['stop_ticks']==70
            and measured['motion_ticks']==0 and event['action']==record['contact']['action'],'time support')
    require(abs(measured['peak_speed']-scores['peak_sample_mps'])<1e-12 and
            abs(measured['drift_mm']-scores['drift_mm'])<1e-10,'score drift')
    if event['approved']:
        require(event['packets']==2 and len(record['pulses'])==1 and record['pulses'][0]['reason']=='matched'
                and all(x['rx']<=event['decision_ms'] for x in record['contact']['samples']),'early decision')
    return {**event,**measured,**scores}


def reduce_site(data):
    s=data['site']
    before,after=(data[k] for k in ARMS)
    layout=data['layout']
    require(layout['id']==s and data['columns']==COLUMNS and
            before['site']==after['site']==s and before['mode']==after['mode'],'identity')
    require(freeze(HERE.parents[2],s)==data['pins'],'changed reference')
    require(before['meta']['delay_substeps']==BASE and
            dict(before['meta'],delay_substeps=SHIFT,extra_wheel_ms=5.5)==after['meta'],'different conditions')
    geom=sha256(serialize([layout['size'],sorted(layout['boxes'])])).hexdigest()
    for key in ('design','map','tasks','route_sha'):
        require(before['hashes'][key]==after['hashes'][key],'different '+key)
    first,second=before['report'],after['report']
    score=paired(first,second,['complete','qualified','approvals','end_ms','home_mm','heading_deg',
        'body_lead_ms','body_overlap_ms','restarts','unknown','gap_mm','wall_m','physics_steps','exact_frames'])
    overview=dict(site=s,label=layout['label'],proposal=before['mode'],reason_0=first['reason'],
                  reason_5_5=second['reason'],**score,geometry_sha=geom)
    visits=[]
    logs=[]
    for arm,group in zip(ARMS,(before,after)):
        rows=[station(r) for r in group['stations']]
        slots={r['station']:r for r in rows}
        require(len(rows)==len(slots) and set(slots)<=set(range(1,4)),'duplicate station')
        visits.append(slots)
        report=group['report']
        require(sum(r['approved'] for r in rows)==report['approvals'] and report['physics_steps']==(report['end_ms']+3200)*2,
                'receipt or physics count')
        logs.append(dict(site=s,arm=arm,delay_ms=0. if arm=='baseline' else 5.5,
                    source=group['source'],**group['hashes']))
    stations=[]
    for index in range(1,4):
        a,b=(v.get(index,{}) for v in visits)
        stations.append(dict(site=s,station=index,reason_0=a.get('reason','not_reached'),
                reason_5_5=b.get('reason','not_reached'),**paired(a,b,STOP_FIELDS)))
    probes=[]
    for obs in data['probes']:
        pixels=bytes.fromhex(obs['rgb_hex'])
        require(sha256(pixels).hexdigest()==obs['rgb_sha'],'frame hash')
        diagnostic=diagnose(np.frombuffer(pixels,np.uint8).reshape(54,96,3))
        require(diagnostic==obs['diagnostic'],'pixel classification')
        probes.append(dict(site=s,arm=obs['arm'],ms=obs['ms'],camera=obs['cam'],
                      x_m=obs['pose'][0],y_m=obs['pose'][1],**diagnostic,rgb_sha=obs['rgb_sha']))
    for arm,item in zip(ARMS,(first,second)):
        require(item['unknown']==sum(p['vote']==2 and p['arm']==arm for p in probes),'missing image')
    return overview,stations,logs,probes


def totals(items,arm):
    records=[r[arm]['report'] for r in items]
    stops=[station(s) for r in items for s in r[arm]['stations']]
    counts={k:sum(r[k] for r in records) for k in COUNTS+('physics_steps','approvals')}
    peaks={k:max(abs(r[k]) for r in stops) for k in ('peak_physics_mps','peak_omega_rad_s',
            'peak_sample_mps','peak_yaw_rad_s','receipt_mm','receipt_deg','drift_mm','delay_photo_ms')}
    return dict(missions=len(items),counts=counts,observed_stops=len(stops),stop_peaks=peaks,
            max_completed_home_mm=max((r['home_mm'] for r in records if r['complete']),default=None),
            min_body_lead_ms=min((r['body_lead_ms'] for r in records if r['body_lead_ms'] is not None),default=None),
            failed=[x['site'] for x in items if not x[arm]['report']['qualified']])


def write_table(out,name,items):
    with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as f:
        table=csv.DictWriter(f,list(items[0]))
        table.writeheader()
        table.writerows(items)


def compile_tables(source,out):
    out.mkdir(parents=True,exist_ok=True)
    require(sorted(p.name for p in source.glob('*.json.gz'))==[s+'.json.gz' for s in SITES],'32 maps required')
    data=[]
    for s in SITES:
        r=json.loads(gzip.decompress((source/(s+'.json.gz')).read_bytes()))
        require(r['site']==s,'wrong map')
        data.append(r)
    summary,stops,logs,probes=zip(*(reduce_site(r) for r in data))
    require(len(set(x['geometry_sha'] for x in summary))==len(SITES),'duplicate geometry')
    write_table(out,'逐图',summary)
    write_table(out,"共同指令",[dict(site=r["site"],**r["prefix"]) for r in data])
    for name,items in [('逐站',stops),('来源',logs),('未知帧对照',probes)]:
        write_table(out,name,[r for block in items for r in block])
    results=dict(device=False,parameter_fit=False,development_maps=len(SITES),
        source='C05_v100',baseline=totals(data,'baseline'),pressure=totals(data,'pressure'),
        pair_better=[r['site'] for r in summary if r['qualified_delta']==1],
        pair_worse=[r['site'] for r in summary if r['qualified_delta']==-1])
    with (out/'摘要.json').open('x') as f:
        json.dump(results,f,ensure_ascii=False,allow_nan=False,indent=2)
        f.write('\n')
    print('PASS',len(summary),'maps,',sum(map(len,stops)),'paired stations')


if __name__=='__main__':
    cmd,path,target=sys.argv[1:]
    if cmd=='collect':
        export(Path(target),Path(path).resolve())
    elif cmd=='report':
        compile_tables(Path(path),Path(target))
    else:
        raise ValueError('collect or report')
