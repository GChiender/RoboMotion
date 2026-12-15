"""Read-only audit. Reconstruct deliveries and control, keeping the scorer outside the worker."""
import json
from hashlib import sha256
from pathlib import Path
import numpy as np
from s2r_newaisle.texture_run import OLD, require, read, roster, digest
from s2r_newaisle.closed_metrics import measure, geometry
from s2r_crossdepth.common import Gate, Freeze
from s2r_crossdepth.common_score import first, load, one
from .fault import PairGate, SITES
from .fault_run import LABEL
from .fault_early import Early
from .fault_metrics import stationary, transitions, rested_start

ROOT=Path(__file__).resolve().parents[3]
HERE=ROOT/'unit_tests/task_p30w_s2r_camloop/fault'
PARENT=ROOT/'unit_tests/task_p30w_s2r_crossdepth/common/SHA256SUMS'
PIN='6de6e7d95c1d6ac95df66efe9d9f62f61fa30238619d7dfa02e8a0f4af2fedde'


def plans():
    require(digest(PARENT)==PIN,'K632 detector version')
    for row in PARENT.read_text().splitlines():
        if row[66:].startswith('Tools/p30w_motion/s2r_crossdepth/common'):
            require(digest(ROOT/row[66:])==row[:64],'K632 source changed')
    return {r['site']:r for r in roster() if r['site'] in SITES}


def hashes(base,site):
    names={'trace':'trace.npz','body':site+'-body.npz','review':'review.json',
           'wide':site+'-wide.npz','channels':site+'-visible.json','camera':site+'-rgb.npz',
           'hold':'hold.npz','schedule':'async.npz','contact':site+'-contact.json'}
    files={k:one(base,name) for k,name in names.items()}
    return files,{k:digest(f) for k,f in files.items()}


def baseline(src):
    site=src['site']
    base=OLD/site
    files,pins=hashes(base/'单穿',site)
    table=base/'核验/单穿.csv'
    require(digest(table)==src['score'] and files['trace']==base/src['source'],'pinned reference')
    r,=read(table)
    require(digest(base/'单穿/设计.json')==src['design'] and
            pins['trace']==src['trace']==r['trace'] and pins['camera']==src['rgb']==r['rgb']
            and pins['body']==r['pose'] and pins['review']==r['log']
            and pins['schedule']==r['async_sha'] and pins['hold']==r['peaks']
            and pins['wide']==r['images_sha'] and pins['channels']==r['messages_sha']
            and r['device']=='0' and r['site']==site,'historical control')
    return pins,r


def replay_stream(path,arm,phase,o,cap,rgb,audit):
    """Check actual accepted serial, exposure digest, delivery, duplicate counts and lock."""
    rec=load(path/'stream.json')
    require(rec['job']==LABEL[arm] and not rec['drops'],'unexpected stream')
    fault=(Early if phase=='early' else Freeze)('clean' if arm=='healthy' else 'total')
    t0=6800 if phase=='early' else 8800
    t1=t0+5700
    wide=[]
    frames={}
    donor={}
    repeated={'front':0,'rear':0,'depth':0}
    for channel,t,before,after,held in rec['captured']:
        require(fault.active(channel,t)==held,'injection interval')
        if held:
            require(after==donor[channel],'payload changed during injection')
            repeated[channel]+=1
        else:
            require(before==after,'dirty outside interval')
            donor[channel]=after
        if channel=='depth':
            require(t==-120+50*len(wide),'depth interval')
            wide.append((t,after))
        else:
            require((t,channel) not in frames and t%100==0,'color interval')
            frames[t,channel]=after
    n=0 if arm=='healthy' else 1
    require(list(repeated.values())==[n*57,n*57,n*114],'full fault coverage')
    with np.load(rgb) as z:
        clock=z['clock'];pixels=z['rgb']
        require(len(clock)==len(frames)==len(pixels),'frame count')
        for i,(row,x) in enumerate(zip(clock,pixels)):
            require((row[0],row[1])==(i//2*100,i%2) and
                    sha256(x.tobytes()).hexdigest()==frames[row[0],('front','rear')[i%2]],'RGB receipt')
    rear={6+t//100:h for (t,c),h in frames.items() if c=='rear'}
    g=PairGate(rear) if arm in ('protected','healthy') else Gate()
    monitor=rec['monitor']
    require(len(monitor)==len(audit)==len(o)+1,'terminal observation')
    serials=np.searchsorted(cap[:,3],np.arange(len(monitor))*20_000_000,side='right')-1
    require(np.all(np.diff(cap[:,3])>0) and np.array_equal(serials[:-1],o[:,15]),'arrival order')
    j=0
    pair_at=depth_at=shadow=None
    front_count=back_count=depth_count=0
    for i,(t,serial,a,stamp,b,pred,ok,problem,x,y) in enumerate(monitor):
        require(t==i*20 and serial==serials[i] and cap[serial,1]==100*(serial-6),'pair delivery')
        if i<len(o):
            require(bool(o[i,18])==bool(problem) and
                    (problem or (o[i,2]==x and o[i,3]==y)),'decision clock')
        start=j
        while j<len(wide) and wide[j][0]+80<=t:j+=1
        require(audit[i][0]==t and audit[i][1]==j,'depth delivery')
        v=g.tick(t,serial,frames.get((cap[serial,1],'front')),wide[start:j],(x,y))
        require(v==pred and (g.views['front'][2],g.views['depth'][0],g.views['depth'][2])==(a,stamp,b),
                'reconstructed veto')
        if v and shadow is None:
            shadow=t
            front_count=a
            back_count=g.views.get('rear',(None,)*3)[2]
            depth_count=b
        if pair_at is None and cap[serial,1]>=t1:pair_at=t
        if depth_at is None and stamp>=t1:depth_at=t
    changed=0
    distance_at=None
    if n:
        ranges=load(path/'range_input.json')
        for t,before,after,granted in ranges:
            require(fault.range_read(t,before)==after,'distance input')
            if t%40==0:
                changed+=int(before!=after)
                if distance_at is None and t>=t1:distance_at=t+(20 if t%80 else 60)
        require(distance_at is not None and pair_at is not None and depth_at is not None,'short trial')
    restored=max(pair_at,depth_at,distance_at) if n else None
    return dict(shadow_ms=shadow,front_repeats=front_count,rear_repeats=back_count if isinstance(g,PairGate) else None,
                depth_repeats=depth_count,range_changed_samples=changed,
                pair_read_ms=pair_at if n else None,depth_read_ms=depth_at if n else None,
                range_read_ms=distance_at,restored_ms=restored)


def audit(root,src,arm,phase,reference):
    site=src['site']
    base=root/('early' if phase=='early' else '')/site/arm/'单穿'
    design=base/'设计.json'
    require(digest(design)==src['design'],'unmatched route')
    cfg=load(design)
    b,s,k=cfg['jobs'][0][:3]
    require(s==site and cfg['device'] is False,'offline')
    zone=cfg['cases'][b]['cfg']
    track=zone['conditions'][k][s]
    geo=sha256(json.dumps([zone['maps'][s],zone['closures'][s]],sort_keys=True).encode()).hexdigest()
    files,pins=hashes(base,site)
    rec,=load(base/'回执.json')
    r=rec['rec']['record']
    require(r['pose']==pins['body'] and r['record']['trace']==pins['trace'] and
            r['record']['exposure']==pins['camera'] and rec['events']==pins['channels'] and
            rec['poses']==pins['wide'] and rec['contact']==pins['contact'],'receipts')
    with np.load(files['trace']) as tr,np.load(files['hold']) as h,\
         np.load(files['body']) as z,np.load(files['schedule']) as au:
        q=z['q'];o=tr['observations'];cmd=tr['command'];req=tr['requested'];pp=tr['plant']
        cap=au['capture'];mit=tr['mit'];peak=h['peak_xy'][160:];spin=h['peak_spin'][160:]
        require(len(cmd)==len(o)==len(pp)==len(peak)==len(spin)==len(mit)==len(au['gyro'])-160
                and np.array_equal(o[:,0],np.arange(len(o))*20)
                and np.array_equal(q[40::40],pp[:len(q[40::40]),:7]),'clock')
    steps=rec['friction']['steps']
    require(steps==(len(o)+160)*40 and rec['friction']['arm']=='C05_v100','plant')
    clock=load(files['channels'])['audit']
    streams=replay_stream(base,arm,phase,o,cap,files['camera'],clock)
    doc=load(files['review']);events=doc['events']
    t0=6800 if phase=='early' else 8800
    t1=t0+5700
    prior=next(e for e in reversed(events) if e['ms']<t0)
    decision=next((e for e in events if e['ms']<track['reference']+3999 and 'STOP' in e['effects']),None)
    trip=first(o[:,18])
    later=first((o[:,0]>=t0)&(o[:,17]==0))
    zero=first((o[:,0]>=t0)&~cmd.any(1))
    detected=next((e['ms'] for e in events if e['local_fault']=='frozen_observations'),None)
    post_release=None
    last=len(o)*20
    active=(peak>.01)|(spin>.05)
    if detected is not None:
        require(trip==detected==streams['shadow_ms'],'trigger')
        j=trip//20
        post_release=first((o[:,0]>=trip)&(o[:,17]>0))
        zcmd=first((o[:,0]>=trip)&~cmd.any(1))
        require(zcmd is not None and not req[j:].any() and not cmd[zcmd//20:].any()
                and post_release is None and not any(e['permit'] for e in events if e['ms']>=trip)
                and all(o[j:,18]) and events[-1]['status']=='REVIEW','latch')
    inside,gap=geometry(q,track)
    n=min(len(o),(track['reference']+3999)//20)
    target=inside[:40*n+1]
    require((len(q)-1)*.5>=track['reference']+1440,'truncated crossing')
    lead,overlap,full=measure(target,active[:n])
    entry=float(np.flatnonzero(target)[0])*.5 if target.any() else None
    still=stationary(active,entry)
    end=streams['restored_ms']
    stale=transitions(o[:,17],t0,end) if end else None
    rising=transitions(req.any(1),t0,end) if end else None
    physical=rested_start(active,t0,end) if end else None
    i=t0//20
    changed=int(not all(v==reference[k] for k,v in pins.items())) if arm=='healthy' else None
    t=min(t1,detected+20) if detected is not None else t1
    stop=stationary(active,last) if trip is not None else None
    locked=int(detected is not None and t0<=detected<t1)
    yaw_excursion=None
    if stale is not None:
        w,x,y,z=q[stale*2:end*2+1,3:7].T
        heading=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
        yaw_excursion=round(float(np.degrees(abs(heading-heading[0]).max())),4)
    result=dict(site=site,phase=phase,arm=arm,provider=cfg['station']['mode'],start_ms=t0 if end else None,
        restore_ms=t1 if end else None,pre_status=prior['status'],enabled_before=int(o[i-1,17]),
        active_before=int(active[i-1]),yaw_cmd_before=round(float(cmd[i-1,2]),5),
        linear_cmd_max=round(float(np.linalg.norm(cmd[i:t1//20,:2],axis=1).max()),6),
        dx200_max_mm=round(1000*float(np.linalg.norm(o[i:t//20,2:4]-o[i-10:t//20-10,2:4],axis=1).max()),4),
        graph_stop_ms=decision['ms'] if decision else None,
        revoke_ms=later,zero_ms=zero,still_for_entry_ms=still,entry_ms=entry,lead_ms=lead,
        zone_motion_ms=overlap if entry is not None else None,window_lead_ms=full,gap_mm=round(gap,3),
        stale_enable_ms=stale,stale_request_ms=rising,stale_motion_ms=physical,trip_ms=trip,
        stale_grant_ms=int(o[i:end//20,17].sum()*20) if end else None,
        stale_start_yaw_deg=yaw_excursion,detected_ms=detected,detect_delay_ms=detected-t0 if detected is not None and end else None,
        miss=int(not locked) if end else None,post_lock_release_ms=post_release,
        final_still_ms=stop,after_recovery_ms=last-end if end else None,**streams,
        final=events[-1]['status'],reason=doc['reason'],end_ms=last,hit=int(bool(doc['hit'])),
        healthy_changed=changed,steps=steps)
    source=dict(site=site,phase=phase,arm=arm,route=geo,design=src['design'],**pins,
                stream=digest(base/'stream.json'),range_input=digest(base/'range_input.json') if end else None,
                receipt=digest(base/'回执.json'),archive_score=src['score'],archive_trace=src['trace'])
    return result,source
