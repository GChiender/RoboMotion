"""Independent 0.5 ms geometry, observed authority and recovery auditing."""
import csv
import json
import math
from pathlib import Path
import sys

import numpy as np

from s2r_async.ground_score import yaw
from s2r_blind import audit as blind
from s2r_impact.spacing import gap
from s2r_passage.measure import shadow
from s2r_vantage import timing_check as clock
from s2r_watch.evaluate import settled, verify_gate
from . import lead

require,sha,OLD = lead.require,lead.sha,lead.OLD
read = lead.study.load


def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        yield from csv.DictReader(f)


def save(path, records):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w = csv.DictWriter(f,fieldnames=records[0])
        w.writeheader()
        w.writerows(records)


def iof(mask):
    a = np.flatnonzero(mask)
    return int(a[0]) if len(a) else None


def when(mask):
    x = iof(mask)
    return 20*x if x is not None else None


def difference(a,b):
    return a-b if None not in (a,b) else None


def checked(manifest, rel):
    path = OLD/rel
    require(sha(path)==manifest[str(rel)],str(rel))
    return path


def inventory():
    seal = OLD/'SHA256SUMS'
    require(sha(seal)==lead.SHA,'prior seal')
    manifest = {p:h for h,p in (line.split('  ',1) for line in seal.read_text().splitlines())}
    cfg = read(checked(manifest,'宽带/设计.json'))
    index = {(r['site'],r['kind']):r for r in rows(checked(manifest,'宽带核验/任务.csv'))}
    require(len(index)==224,'old inventory')
    return manifest,cfg,index


def history(manifest, cfg, index):
    """First attack and second entry counted separately. Keep all 64 original outcomes."""
    events = {(r['site'],r['kind'],int(r['event'])):r for r in rows(checked(manifest,'宽带核验/入区.csv'))}
    openings = {}
    for r in rows(checked(manifest,'宽带核验/时序.csv')):
        if r['person_x'] and r['kind'] in lead.KIND.values():
            openings.setdefault((r['site'],r['kind']),r)
    records = []
    for (site,k),row in sorted(index.items()):
        if k not in lead.KIND.values():
            continue
        c = cfg['conditions'][k][site]
        at = c['at']+c['start']
        source = checked(manifest,'宽带/'+k+'/lookout/'+site+'-body.npz')
        require(sha(source)==row['pose'] and manifest[row['source']]==row['trace'],'old source')
        with np.load(source) as z:
            q = z['q']
        segment,zone,*_ = clock.positions(q,c,False)
        starts = clock.starts(zone)
        require(len(starts)==2 and starts==[float(events[site,k,i]['start']) for i in (1,2)] and
                float(row['entry_ms'])==starts[0] and at==float(row['expected_ms']),'old episodes')
        tick = openings[site,k]
        t = int(tick['t'])
        require(t>=at and t<at+20 and np.array_equal(q[t*2,:2],[float(tick['x']),float(tick['y'])]),
                'first sampled point')
        v = dict(site=site,direction=k[6:],onset_ms=at,first_sample_ms=t,first_entry_ms=starts[0],
                 inside_at_appearance=int(zone[at*2]),first_frame_inside=int(zone[t*2]),
                 raw_ms=int(row['raw_seen_ms']),range_ms=int(row['range_ms']),
                 visual_ms=int(row['vision_ms']),alarm_ms=int(row['alarm_ms']),
                 lead_ms=starts[0]-float(row['alarm_ms']),deny_ms=int(row['deny_ms']),
                 zero_ms=int(row['zero_ms']),stable_ms=int(row['stable_ms']),
                 first_still=int(events[site,k,1]['still']),first_overlap_ms=float(events[site,k,1]['overlap']),
                 second_entry_ms=starts[1],second_still=int(events[site,k,2]['still']),
                 second_overlap_ms=float(events[site,k,2]['overlap']),resume_ms=int(row['resume_ms']),
                 overlap_ms=float(row['overlap_ms']),chosen=int(row['chosen']),trace=row['trace'],pose=row['pose'])
        require(v['overlap_ms']==v['first_overlap_ms']+v['second_overlap_ms'] and
                segment[at*2]==1 and segment[(at+2540)*2]==2,'old times')
        records.append(v)
    require(len(records)==64,'old cases')
    return records


def geometry(q,c):
    """Reconstruct a straight world-space line from the fixed plan, before projection."""
    t = .0005*np.arange(len(q))-.001*(c['at']+c['start'])
    if c['lead']=='original':
        _,zone,_,sector,mm,_,_,(x,y,_,live) = clock.positions(q,c,False)
        return x,y,live,zone,sector,mm
    v = c['velocity']
    travel = v*t
    if c['lead']=='ramp':
        # Convert the acceleration phase independently by splitting at the two knots.
        b = .45/v
        e = b+.8-v
        travel = np.where(t<=b,travel,np.where(t<e,.45+v*(t-b)+.5*(t-b)**2,
                                               .45+(.8**2-v**2)/2+.8*(t-e)))
    a,b,h = c['anchor']
    d = (travel-1.35)*c['side']
    x = a+1.4*math.cos(h)-d*math.sin(h)
    y = b+1.4*math.sin(h)+d*math.cos(h)
    live = (t>=-1.e-12)&(travel<=2.7+1.e-12)
    dx,dy = x-q[:,0],y-q[:,1]
    co,si = np.cos(yaw(q)),np.sin(yaw(q))
    fw,lat = dx*co+dy*si,dy*co-dx*si
    inside = live & clock.inside(fw,lat)
    sector = inside|(live&(np.round(fw,2)>=.64)&(np.round(fw,2)<=1.9)&(np.abs(np.round(lat,2))<=1.10))
    mm = np.where(live,1000*gap(fw,lat),np.inf)
    return x,y,live,inside,sector,mm


def stable(quiet,deny):
    """End of the first full 25-interval standstill since withdrawal."""
    if deny is None or len(quiet)-deny//20<25:
        return None
    hits = np.lib.stride_tricks.sliding_window_view(quiet[deny//20:],25).all(axis=1)
    j = iof(hits)
    return None if j is None else deny+20*(j+25)


def validate_range(scene,o,scan,pose,truth):
    x,y,live,zone,sector,mm = truth
    n = len(o)
    data = scan[6:6+n]
    require(len(data)==n and np.array_equal(o[:,0],data[:,0]),'range clock')
    hidden = shadow(scene['boxes'],pose[::40],x[::40],y[::40],live[::40])
    raw = (sector[::40]&~hidden)[:n]
    require(np.array_equal(raw,~data[:,2].astype(bool)),'unoccluded return')
    stamp,current,veto = clock.schedule(scan[:,0],scan[:,2])
    valid = current&~veto&(scan[:,0]-stamp<=100)
    require(np.array_equal(valid[6:6+n],o[:,10]) and np.array_equal(data[:,1],stamp[6:6+n])
            and np.all(o[:,0]-stamp[6:6+n]<=100),'delayed range')
    return raw,int(np.count_nonzero(hidden[:n]))*20


def paired(manifest,index,site,kind,trace,onset,original):
    reference = index[site,kind if original else 'avoid_clear']
    prior = checked(manifest,reference['source'])
    pos = len(trace['command']) if original else math.ceil(onset/20)
    with np.load(prior) as old:
        for k in ('plant','command','requested','observations','mit'):
            require(np.array_equal(trace[k][:pos],old[k][:pos]),site+' control prefix '+k)
    return pos*20,reference['trace']


def analyze(root,j,source):
    manifest,cfg,index = source
    site,key = j['site'],j['kind']
    c = lead.setup(j,cfg)
    original = j['profile']=='original'
    at = c['at']+c['start']
    base = root/j['trial']/key/'lookout'
    folder = base/'mask/alert'
    (trace,) = folder.rglob('trace.npz')
    meta = read(trace.with_name('review.json'))
    rec = read(base/(site+'-run.json'))
    body = base/(site+'-body.npz')
    require(sha(body)==rec['pose'] and sha(trace)==rec['record']['trace'],'trial identity')
    with np.load(body) as z:
        q = z['q']
    with np.load(trace) as z:
        obs = z['observations']
        cmd = z['command']
        req = z['requested']
        n = len(cmd)
        require(len(q)==n*40+1 and np.array_equal(q[::40],np.vstack([z['warm'][-1,:7],z['plant'][:,:7]]))
                and np.array_equal(obs[:,0],np.arange(n)*20) and n*20<=j['limit_ms'] and
                np.isfinite(q).all() and np.isfinite(z['mit']).all(),'plant and MIT')
        matched,ref = paired(manifest,index,site,key,z,at,original)
    with np.load(trace.parent.parent/'ranges.npz') as z:
        scan = z['samples']
    with np.load(trace.parent.parent/'hold.npz') as z:
        xy = z['peak_xy'][160:]
        spin = z['peak_spin'][160:]
        tilt = float(z['max_tilt'][160:].max())
    with np.load(trace.parent.parent/'async.npz') as z:
        capture = z['capture']
    with np.load(folder/(site+'-rgb.npz')) as z:
        frames = z['rgb']
        times,cam,base_code,code = z['clock'].T
    raw,classified = blind.scores(frames,True)
    require(np.array_equal(base_code,raw) and np.array_equal(classified,code)
            and np.array_equal(code,capture[(times+600)//100,4+cam])
            and np.array_equal(times,np.repeat(np.arange(0,capture[-1,1]+1,100),2))
            and np.isfinite(obs).all() and np.all((obs[:,16]>=0)&(obs[:,16]<=230)),'camera delivery')
    release = verify_gate(base/(site+'-gate.json'),obs,scan[6:],req,cmd,
                          {t for a,t,b in meta['restarts']},cfg['home'],xy,spin)
    require(release==3000 and meta['start']==c['at'],'initial authorization')
    truth = geometry(q,c)
    x,y,live,zone,sector,mm = truth
    raw_range,hidden_ms = validate_range(cfg['maps'][site],obs,scan,q,truth)
    t = np.arange(n)*20
    active = t>=at
    enable = obs[:,17].astype(bool)
    graph = clock.authority(meta['events'],t)
    require((enable<=graph).all() and not req[~enable].any(),'unauthorized request')
    occupied = clock.overlap(zone[:-1],np.ones(n,dtype=bool))
    overlap = float(occupied@enable)
    upper = float(occupied@graph)
    entries = clock.starts(zone)
    entry = entries[0] if entries else None
    quiet = (xy<=.01)&(spin<=.05)&~enable&~cmd.any(axis=1)
    still = bool(entries) and all(settled(e,xy,spin,enable,cmd) for e in entries)
    require(still==(bool(entries) and all(clock.confirmed(e,quiet) for e in entries)),'stationary check')
    range_ms = when(active&(obs[:,10]==0))
    visual_ms = when(active&(obs[:,11]==1))
    alarm = clock.earliest([range_ms,visual_ms])
    deny = when(active&~enable)
    veto = when(active&~graph)
    zero = when(active&~enable&~cmd.any(axis=1))
    rest = stable(quiet,deny)
    depart = None if live[-1] else (int(np.flatnonzero(live)[-1])+1)*.5
    cleared = None if zone[-1] or not entries else (int(np.flatnonzero(zone)[-1])+1)*.5
    restarts = meta['restarts']
    for begin,restart,since in restarts:
        require(int(since)>=begin and restart-since>=2000 and restart%20==0 and
                enable[restart//20] and not enable[begin//20:restart//20].any(),'clearance credit')
    resume = restarts[-1][1] if restarts else None
    moved = 0.
    awake = None
    if resume is not None:
        i = resume//20
        awake = when((t>=resume)&enable&cmd.any(axis=1))
        moved = float(np.linalg.norm(q[::40][min(i+50,n),:2]-q[40*i,:2]))
    review = next((e['ms'] for e in meta['events'] if e['status']=='REVIEW'),None)
    if review is not None:
        require(not enable[review//20:].any() and not req[review//20:].any() and
                not cmd[review//20:].any(),'motion after review')
    wait = difference(resume,cleared)
    clean = not (meta['hit'] or meta['issue'] or meta['unqualified'] or meta['fault'])
    observed = (n*20==j['limit_ms'] and depart is not None and cleared is not None)
    renewed = bool(awake is not None and wait is not None and wait>=2000 and moved>=.02)
    passed = bool(observed and clean and still and not overlap and not upper and mm.min()>0
                  and renewed and tilt<45 and not original)
    first_image = iof((code==1)&(times>=at))
    camera_ms = int(times[first_image]-4*cam[first_image]) if first_image is not None else None
    flags = dict(profile=j['profile'],site=site,side=j['side'],trial=j['trial'],
                 velocity=j['velocity'] if not original else 1.,onset_ms=at,horizon_ms=n*20,
                 origin_inside=int(zone[at*2]),first_tick_inside=int(zone[40*math.ceil(at/20)]),
                 camera_stamp_ms=camera_ms,raw_range_ms=when(active&raw_range),
                 raw_sample_ms=when(active&raw_range&(t%40==0)),range_ms=range_ms,vision_ms=visual_ms,
                 alarm_ms=alarm,deny_ms=deny,graph_deny_ms=veto,zero_ms=zero,stable_ms=rest,
                 entry_ms=entry,lead_ms=difference(entry,alarm),settled_margin_ms=difference(entry,rest),
                 entries=len(entries),quiet_before=int(still),occupied_ms=float(occupied.sum()),
                 upper_ms=upper,overlap_ms=overlap,exit_ms=cleared,depart_ms=depart,
                 complete_window=int(observed),restarts=len(restarts),resume_ms=resume,resume_after_exit_ms=wait,
                 moving_ms=awake,move_first_sec_m=moved,recovered=int(renewed),review_ms=review,
                 gap_mm=float(mm.min()),hidden_ms=hidden_ms,tilt_deg=tilt,reason=meta['reason'],
                 passed=int(passed),camera_age_max_ms=float(obs[:,16].max()),matched_prefix_ms=matched,
                 reference=ref,trace=rec['record']['trace'],pose=rec['pose'])
    # Keep compact machine-readable series for every control interval.
    data = np.column_stack([t,q[:-1:40,:2],yaw(q[:-1:40]),x[:-1:40],y[:-1:40],live[:-1:40],
                            occupied,raw_range,scan[6:n+6,1],obs[:,10],obs[:,11],obs[:,16],obs[:,7],
                            graph,enable,cmd,xy,spin,quiet])
    return flags,data,dict(trial=j['trial'],configuration=c,
           interval_entries_ms=entries,restarts=restarts,events=[{k:e[k] for k in
           ('ms','status','permit','stop','effects','reason')} for e in meta['events'] if
           e['status'] in ('REVIEW','HOLD') or e['effects'] or abs(e['ms']-at)<250])


COLUMNS = ['t_ms','x_m','y_m','yaw_rad','target_x_m','target_y_m','present',
           'inside_ms','range_raw','range_stamp_ms','sensor_clear','vision_block','age_ms',
           'blocked','permit','enabled','vx','vy','omega','peak_xy','peak_spin','quiet']


def bounds(items,key):
    vals = [v[key] for v in items if v[key] is not None]
    return [min(vals),max(vals)] if vals else [None,None]


def stats(items):
    return dict(n=len(items),entered=sum(bool(v['entries']) for v in items),
                still=sum(v['quiet_before'] for v in items),
                overlap=sum(v['overlap_ms']>0 or v['upper_ms']>0 for v in items),
                partial=sum(not v['complete_window'] for v in items),
                timeout=sum(v['reason']=='hold_timeout' for v in items),
                recovered=sum(v['recovered'] for v in items),passed=sum(v['passed'] for v in items),
                **{key:bounds(items,key) for key in ('lead_ms','settled_margin_ms','gap_mm',
                  'resume_after_exit_ms','move_first_sec_m','camera_age_max_ms','overlap_ms','hidden_ms')})


def run(root,dest):
    source = inventory()
    old = history(*source)
    freeze = read(root/'冻结.json')
    jobs = lead.design()
    require(freeze['jobs']==jobs and freeze['source']==sha(Path(lead.__file__)) and
            freeze['plan']==sha(lead.HERE/'plan.md') and freeze['inputs']==lead.SHA, 'changed trial')
    traces = dict(columns=np.asarray(COLUMNS))
    documents = []
    results = []
    for j in jobs:
        row,series,item = analyze(root,j,source)
        traces[j['trial']] = series
        documents.append(item)
        results.append(row)
        if len(results)%16==0:
            print('checked',len(results),flush=True)
    require(len(documents)==len(results)==128 and len(traces)==129,'incomplete')
    # Empty trials cannot be promoted into successful crossing trials.
    legacy = [v for v in results if v['profile']=='original']
    for v in legacy:
        u = next(r for r in old if r['site']==v['site'] and
                 r['direction']==lead.KIND[v['side']][6:])
        require(v['pose']==u['pose'] and v['entry_ms']==u['first_entry_ms'] and
                all(v[k]==u[k] for k in ('lead_ms','overlap_ms','zero_ms','stable_ms','alarm_ms')),
                'old event disagreement')
    summary = dict(seal=lead.SHA,old=dict(n=len(old),at_appearance=sum(v['inside_at_appearance'] for v in old),
              first_sample=sum(v['first_frame_inside'] for v in old),prior_alert=sum(v['lead_ms']>0 for v in old),
              first_still=sum(v['first_still'] for v in old),second_still=sum(v['second_still'] for v in old),
              first_overlap_ms=bounds(old,'first_overlap_ms'),second_overlap_ms=bounds(old,'second_overlap_ms'),
              lead_ms=bounds(old,'lead_ms'),matches=len(legacy)))
    for name,items in [('fixed_main',[v for v in results if v['profile']=='fixed' and v['onset_ms']==8104]),
                       ('fixed_phase',[v for v in results if v['profile']=='fixed' and v['onset_ms']!=8104]),
                       ('ramp',[v for v in results if v['profile']=='ramp'])]:
        summary[name] = stats(items)
        summary[name]['speeds'] = {str(v):stats([r for r in items if r['velocity']==v])
                                   for v in sorted({r['velocity'] for r in items})}
    dest.mkdir(parents=True,exist_ok=True)
    save(dest/'旧例.csv',old)
    save(dest/'短窗.csv',results)
    with (dest/'时序.npz').open('xb') as f:
        np.savez_compressed(f,**traces)
    with (dest/'事件.jsonl').open('x') as f:
        for item in documents:
            print(json.dumps(item,ensure_ascii=False,allow_nan=False,separators=(',',':')),file=f)
    for name,obj in [('冻结',freeze),('统计',summary)]:
        with (dest/(name+'.json')).open('x') as f:
            print(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),file=f)
    print('verified',summary['old'])


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
