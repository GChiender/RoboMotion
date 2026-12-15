"""Make compact, deterministic evidence from actual sensor, plant and dispatch logs."""
import csv
import gzip
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from s2r_waitstation import audit,scene
from s2r_waitstation.scene import require,load,sha,HERE
from .patrol import BASE,SHIFT
from .patrol_metrics import window

PARENT='b01ffb883f033a4d31c285e7c063e0828d289048628f48832d8715ec18003394'
SITES=tuple(f'K{i}' for i in range(601,633))
COLUMNS=['ms','x_m','y_m','vx_mps','vy_mps','wz_rad_s','peak_xy_mps','peak_spin_rad_s','bad_interval']
COUNTS=('complete','qualified','end_ms','panels','signed','steps','restarts','exact_frames',
        'unknown','alarm_signed','passed','denied','stopped500','zero_overlap','docked')
MEASURE=('home_mm','heading_deg','wall_m','gap_mm','body_lead_ms','body_overlap_ms','cmd_lead_ms','cmd_overlap_ms')


def serialize(value):
    return json.dumps(value,ensure_ascii=False,allow_nan=False,sort_keys=True,separators=(',',':')).encode()


def freeze(root,site):
    manifest=HERE.parent/'SHA256SUMS'
    require(sha(manifest)==PARENT,'parent signature')
    paths=[HERE/'评估/巡检.csv']
    paths.extend((HERE/'试验/ok'/site/d).resolve() for d in [
        '单穿/设计.json','单穿/回执.json','核验/单穿.json','核验/单穿.csv','核验/单穿签收.csv'])
    pins={str(p.relative_to(root)):sha(p) for p in paths}
    doc=manifest.read_text()
    for name,digest in pins.items():
        require(f'{digest}  {name}\n' in doc,'unverified parent '+name)
    return pins


def capture(z,peak,spin,d):
    i,j=d['captured']//20,d['decision']//20
    n=j-i
    require(n==70 and i>0,'expected photo-to-receipt interval')
    state=z['plant'][i-1:j]
    ob=z['observations'][i:j]
    bad=((ob[:,1]!=d['step']) | (ob[:,6]!=1) | (ob[:,17]!=1) | (ob[:,7]!=0) | (ob[:,18]!=0)
         | np.any(z['command'][i:j]!=0,axis=1) | np.any(z['requested'][i:j]!=0,axis=1))
    return np.column_stack([np.arange(i,j+1)*20,state[:,[0,1,7,8,12]],np.r_[0.,peak[i:j]],
                            np.r_[0.,spin[i:j]],np.r_[0,bad]])


def measure(folder,site,design,shift):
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
    require(meta['delay_substeps']==(SHIFT if shift else BASE) and
            meta.get('extra_wheel_ms',0)==(5.5 if shift else 0) and
            grip.get('extra_wheel_steps',0)==(11 if shift else 0),'step schedule')
    steps=grip['steps']
    require(grip['arm']=='C05_v100' and steps==(160+len(z['plant']))*40 and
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


def paired(stress,site):
    require(site in SITES,'site')
    before=HERE/'试验/ok'/site
    after=stress/'ok'/site
    pins=freeze(HERE.parents[2],site)
    design=load(before/'单穿/设计.json')
    normal=measure(before,site,design,False)
    pressure=measure(after,site,design,True)
    for key in ('design','map','route_sha','tasks'):
        require(normal['hashes'][key]==pressure['hashes'][key],'changed '+key)
    require(dict(normal['meta'],delay_substeps=SHIFT,extra_wheel_ms=5.5)==pressure['meta'],'physical parameters')
    require(normal['hashes']['trace']!=pressure['hashes']['trace'],'duplicate trajectory')
    with (HERE/'评估/巡检.csv').open(encoding='utf-8-sig') as f:
        r,=(r for r in csv.DictReader(f) if r['arm']=='ok' and r['site']==site)
    require(all(normal['hashes'][k]==r[k] for k in ('trace','log','rgb','stand','contact','shaft'))
            and all(normal['report'][k]==int(r[k]) for k in ('complete','qualified','exact_frames','unknown','approvals')),
            'old ledger')
    rooms=[]
    for folder in (before,after):
        p,=folder.rglob('地图.json')
        rooms.append(load(p)[site])
    require(rooms[0]==rooms[1] and rooms[0]['id']==site,'map changed')
    probes=optics(before,after,normal,pressure)
    prefix=common(before/normal["source"],after/pressure["source"])
    return dict(site=site,columns=COLUMNS,pins=pins,layout=rooms[0],prefix=prefix,probes=probes,baseline=normal,pressure=pressure)


def export(directory,stress,sites=SITES):
    directory.mkdir(parents=True,exist_ok=True)
    for site in sites:
        data=paired(stress,site)
        with (directory/(site+'.json.gz')).open('xb') as f:
            f.write(gzip.compress(serialize(data),compresslevel=6,mtime=0))
        print(site,data['pressure']['report']['reason'],flush=True)


def optics(before,after,normal,pressure):
    """Collect the union of unknown exposures, including counterpart frames when available."""
    from s2r_waitstation.edge_sweep import sample,diagnose
    pairs=[]
    disputed=set()
    for folder,trial in ((before,normal),(after,pressure)):
        f,=folder.rglob(trial['site']+'-rgb.npz')
        with np.load(f) as rig:
            clock=rig['clock']
        i=np.arange(len(clock))
        require(len(i)==trial['report']['exact_frames'] and
                np.array_equal(clock[:,:2],np.c_[i//2*100,i%2]),'exposure clock')
        bad=np.flatnonzero(clock[:,3]==2)
        require(len(bad)==trial['report']['unknown'],'unknown frames')
        disputed.update(bad.tolist())
        pairs.append((folder/trial['source'],f,clock))
    if not disputed:
        return []
    rows=[]
    for arm,(path,f,clock) in zip(('baseline','pressure'),pairs):
        with np.load(path) as z:
            q=np.vstack([z['warm'][-2:,:7],z['plant'][:,:7]])
        with np.load(f) as rig:
            pixels=rig['rgb']
        for j in sorted(disputed):
            if j>=len(clock):
                continue
            ms,cam,raw,vote=map(int,clock[j])
            frame=pixels[j]
            diag=diagnose(frame)
            require(diag['vote']==vote and diag['raw']==raw,'image diagnosis')
            pose=sample(q,ms,cam)
            rows.append(dict(arm=arm,ms=ms,cam=cam,pose=pose.tolist(),diagnostic=diag,
                             rgb_sha=sha256(frame.tobytes()).hexdigest(),rgb_hex=frame.tobytes().hex()))
    return rows


def common(old,new):
    """Bound a path comparison by the first change of external velocity command."""
    from .patrol_metrics import divergence
    with np.load(old) as z,np.load(new) as p:
        require(np.array_equal(z['axis'],p['axis']) and list(z['axis'][-4:])==[
            s+'_foot_joint' for s in ('FL','FR','RL','RR')],'velocity order')
        warm=divergence(z['warm'],p['warm'])
        command=divergence(z['command'],p['command'])
        request=divergence(z['requested'],p['requested'])
        mit=divergence(z['mit'],p['mit'])
        a,b=z['plant'],p['plant']
        n=command if command is not None else min(len(a),len(b))
        require(n>0 and np.array_equal(z['command'][:n],p['command'][:n]),'common prefix')
        xy=1000*np.linalg.norm(a[:n,:2]-b[:n,:2],axis=1)
        wheels=np.max(np.abs(a[:n,-4:]-b[:n,-4:]),axis=1)
        return dict(warm_mismatch_ms=None if warm is None else -3200+(warm+1)*20,
                    mit_mismatch_ms=None if mit is None else mit*20,
                    request_mismatch_ms=None if request is None else request*20,
                    command_mismatch_ms=None if command is None else command*20,
                    common_control_ms=20*n,peak_xy_mm=float(xy.max()),
                    peak_wheel_rad_s=float(wheels.max()),end_xy_mm=float(xy[-1]))
