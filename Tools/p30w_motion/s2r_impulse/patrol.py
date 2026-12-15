"""Require the same maps and work orders under the archived pair and the new timing."""
import json,sys,subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from hashlib import sha256
import numpy as np
from s2r_waitstation import audit,scene
from s2r_waitstation.scene import load,require,sha
from s2r_driveclock import patrol_evidence as ev,patrol_tables as pt,agent
from s2r_driveclock.patrol_evidence import capture,COUNTS,MEASURE,serialize
from s2r_driveclock.patrol_metrics import window
from s2r_driveclock.context import HERE as BASE
from .context import HERE
from .routes import SHIFT
from .segment import check,output
from .grid import load as candidates

def measure(folder,site,design):
    item=audit.matrix(folder,design)[site]
    row,images,p,rgb,entry,lookout=item
    mode=design['wheelhold']['mode']
    require(design['device'] is False and row['device']=='0' and entry['extended'],'offline station only')
    with scene.sensors('ok') as sensors:
        _,events=audit.check_stop(folder,site,item,'ok',mode)
    counts,=sensors
    shaft=lookout/(site+'-shaft.json')
    require(sha(shaft)==entry['shaft'] and counts==load(shaft),'shaft')
    contact=load(lookout/(site+'-contact.json'))['decisions']
    z=audit.series(p)
    doc=load(p.with_name('review.json'))
    metrics=audit.motion.inspect(z,doc,contact)
    outcome=load(p.parents[1]/'result.json')
    meta=outcome['meta']
    grip=entry['friction']
    require(meta['delay_substeps']==SHIFT and
            meta.get('extra_wheel_ms',0)==4. and
            grip.get('extra_wheel_steps',0)==8,'step schedule')
    steps=grip['steps']
    require(grip['cycles']*40==steps and grip['arm']=='C05_v100' and steps==(160+len(z['plant']))*40 and
            int(row['end_ms'])==len(z['plant'])*20 and grip['checks']==(steps+30)//31 and
            0<grip['peak_Nm']<=.750000001,'physics')
    hold=p.parents[1]/'hold.npz'
    require(sha(hold)==outcome['proof_sha'],'substep evidence')
    with np.load(hold) as samples:
        peak,spin=samples['peak_xy'][160:],samples['peak_spin'][160:]
        require(peak.shape==spin.shape==(len(z['plant']),),'substep boundaries')
    stations=[]
    for event,d,scored in zip(events,contact,metrics,strict=True):
        i=event['station']
        pulses=[x for x in counts if x['station']==i]
        if event['approved']:
            require(len(pulses)==1 and len(pulses[0]['samples'])==3 and pulses[0]['reason']=='matched'
                    and len(d['samples'])==2 and all(x['rx']<=d['decision'] for x in d['samples']),'approval')
        positions=capture(z,peak,spin,d)
        proof=window(positions)
        require(abs(proof['drift_mm']-scored['drift_mm'])<1e-10 and
                abs(proof['peak_sample_mps']-scored['peak_speed'])<1e-12,'station endpoints')
        stations.append(dict(event=event,measurement=scored,samples=positions.tolist(),contact=d,pulses=pulses))
    if int(row['complete']):
        require(len(stations)==3 and all(d['event']['approved'] for d in stations),'incomplete station')
    report={k:int(row[k]) for k in COUNTS}
    report.update({k:float(row[k]) if row[k] else None for k in MEASURE})
    report.update(reason=row['reason'],physics_steps=steps,approvals=sum(x['approved'] for x in events))
    hashes={k:row[k] for k in ('trace','log','rgb','stand','monitor','route','case_sha')}
    hashes.update(contact=entry['contact'],shaft=entry['shaft'],hold=outcome['proof_sha'],
        result=sha(p.parents[1]/'result.json'),design=sha(folder/'单穿/设计.json'),
        score=sha(folder/'核验/单穿.csv'),tasks=sha256(serialize(doc['tasks'])).hexdigest(),
        map=outcome['map_sha'],route_sha=outcome['route_sha'])
    hashes.update({k:sha256(x.tobytes()).hexdigest() for k,x in z.items()})
    return dict(site=site,mode=mode,report=report,hashes=hashes,meta=meta,friction=grip,
                stations=stations,restarts=doc['restarts'],source=row['source'])


def inspect(root,site,strict=True):
    require(site in ev.SITES,'unknown map')
    archived=agent.review(BASE/'试验',site)
    old=ev.paired(BASE/'试验',site)
    pt.reduce_site(old)
    folder=root/'ok'/site
    d=load(folder/'单穿/设计.json')
    if strict:
        with TemporaryDirectory() as temp:
            out=Path(temp)
            scene.grade(folder,out,'ok',d)
            for k in ('单穿.json','单穿.csv','单穿签收.csv'):
                require(sha(out/k)==sha(folder/'核验'/k),'non-reproducible score')
    result=measure(folder,site,d)
    left=old['baseline']
    reference=old['pressure']
    h=result['hashes']
    require(result['mode']==archived['proposal'] and dict(left['meta'],delay_substeps=SHIFT,extra_wheel_ms=4.)==result['meta'],'conditions')
    require(all(left['hashes'][key]==h[key] for key in ('design','map','tasks','route_sha')),'different order')
    require(len({s['hashes']['trace'] for s in [left,reference,result]})==3,'no intervention')
    path,=folder.rglob('地图.json')
    layout=load(path)[site]
    require(layout==old['layout'],'geometry')
    geo=sha256(serialize([layout['size'],sorted(layout['boxes'])])).hexdigest()
    decision=agent.merge(site,[left['report'],reference['report']])
    combined=agent.merge(site,[reference['report'],result['report']])
    approved=int(decision['qualified'] and combined['qualified'])
    reason=[v for v,r in zip(('base','trial','stress'),(left,result,reference)) if any(r['report'][k]!=x for k,x in agent.FIELDS.items())]
    require(bool(approved)==(not reason),'unresolved')
    r=result['report']
    row=dict(site=site,proposal=archived['proposal'],label=layout['label'],shape=geo,
            previous=decision['qualified'],approved=approved,rejected=' '.join(reason) if reason else 'none',
            source=result['source'],**r,**{k:h[k] for k in ('trace','log','rgb','tasks','shaft','contact','hold','mit','plant')},
            home_base=left['report']['home_mm'],home_pressure=reference['report']['home_mm'],
            base_trace=left['hashes']['trace'],pressure_trace=reference['hashes']['trace'],device=0)
    stations=[]
    for z in result['stations']:
        metrics=pt.station(z)
        i=int(metrics['station'])
        pic=(folder/result['source']).with_name(f'station{i}.png')
        stations.append(dict(site=site,station=i,photo=sha(pic),**{key:metrics[key] for key in pt.STOP_FIELDS}))
    require(len(stations)==len({q['station'] for q in stations}) and sum(q['approved'] for q in stations)==row['approvals'],'station checks')
    return row,stations

def worker(job):
    root,s=job
    response=inspect(root,s)
    print(s,response[0]['qualified'],response[0]['rejected'],flush=True)
    return response

def group(root,out,workers):
    check()
    require(candidates(HERE/'标定')[0]==(4,0) and 1<=workers<=10,'test plan')
    with ProcessPoolExecutor(workers) as pool:outputs=list(pool.map(worker,[(root,s) for s in ev.SITES]))
    sites=[a for a,b in outputs]
    stations=[s for a,b in outputs for s in b]
    require(len({a['shape'] for a in sites})==32,'unique')
    out.mkdir(exist_ok=False)
    output(out,'工单',sites)
    output(out,'到站',stations)
    total={k:sum(x[k] for x in sites) for k in ['complete','qualified','approved','approvals','physics_steps','exact_frames','unknown','docked','restarts']}
    summary=dict(**total,sites=len(sites),stations=len(stations),
           review=[r['site'] for r in sites if not r['approved']],candidate_failed=[r['site'] for r in sites if not r['qualified']],
           max_home_mm=max(x['home_mm'] for x in sites if x['complete']),worst_shift=max(x['drift_mm'] for x in stations),
           max_position=max(x['receipt_mm'] for x in stations),max_heading=max(abs(x['receipt_deg']) for x in stations),
           closer=sum(x['home_mm']<x['home_base'] for x in sites if x['complete']),
           lag=4,hardware=False)
    (out/'摘要.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print(summary,flush=True)

if __name__=='__main__':group(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]))
