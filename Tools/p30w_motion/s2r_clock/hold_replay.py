"""No dispatch, no network. Physical states enter camera/telemetry synthesis and the referee only."""
import csv,json,math,random,sys
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np
from patrol30.mission import panel,classify
from s2r_jointloop import sight
from s2r_jointloop.bus import PairBus
from s2r_jointloop.land import GeometryGate
from s2r_jointloop.land_camera import render
from s2r_traction.hold_guard import Conservative
from s2r_traction.halls import layouts
from . import hold

TIMES=(3000,5000,10000,15000,20000,24000,25600,25660,26000,30600)


def need(v,why):
    if not v:raise ValueError(why)


def csv_read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def digest(p):return sha256(p.read_bytes()).hexdigest()


def judge(q,i,goal):
    need(124<=i<len(q),'score span')
    rows=q[i-124:i+1]
    w,x,y,z=q[i,3:7]
    yaw=math.atan2(2.*(w*z+x*y),w*w+x*x-y*y-z*z)
    err=abs(math.degrees(math.remainder(yaw-goal[2],math.tau)))
    dist=math.dist(q[i,:2],goal[:2])
    speed=np.hypot(rows[:,7],rows[:,8])
    spin=np.abs(rows[:,12])
    stopped=(speed<=.01)&(spin<=.05)
    return dict(true_mm=dist*1000.,true_deg=err,true_still=bool(stopped.all()),
           last_500=bool(stopped[-25:].all()),max_v_mm_s=float(speed.max())*1000.,
           physical=bool(stopped.all() and dist<=.08 and err<=5.))


def pose(row):
    w,x,y,z=map(float,row[3:7])
    return float(row[0]),float(row[1]),math.atan2(2.*(x*y+w*z),1.-2.*(y*y+z*z))


def packet(q,i):
    x,y,h=pose(q[i])
    return i*20,round(x,6),round(y,6),round(h,5)


def motion(q):
    monitor=Conservative(True)
    frames=[]
    for i,row in enumerate(q):
        t,x,y,_=packet(q,i)
        gyro=round(float(.25*q[max(0,i-1),12]+.75*row[12]),5)
        monitor.observe(t,(x,y),gyro,t,t-5)
        frames.append((t,bool(monitor.stop and not monitor.fault)))
    return frames


def vision(q,start):
    bus=PairBus()
    rng=random.Random(1218)
    out=[]
    previous=pose(q[0])
    origin=None
    for t in range(-80,len(q)*20,20):
        p=pose(q[max(0,t//20)])
        if start is not None and t==start:origin=p
        for c in (0,1):
            flag,lag,_=sight.packet(origin,start,t,p,previous,c,rng)
            stamp=t+80-4*c
            bus.push((t+80)//20,c,stamp,stamp+lag,flag)
        previous=p
        if t>=0:
            visual=bus.tick(t+80)
            point=None if origin is None else sight.marker(origin,t-start)
            near=sight.observe(p,point)
            out.append((t,bool(not visual['block'] and near)))
    return out


def picture(now,seed,kind):
    masked=kind=='unknown'
    img=panel('normal' if kind=='normal' else 'alarm',seed,cover=masked)
    return dict(stamp=now-200,digest=sha256(img.tobytes()).hexdigest(),label=classify(img))


def confirmation(now,incident,proof):
    return dict(stamp=now-80,source='simulation',incident=incident,
           digest=proof['digest'],exposure=proof['stamp'],confirmed=True)


def stamp(now,prior,q,goal,gate,scene,seed):
    i=now//20
    frame=render(scene,prior*20,q[prior,:7],seed=seed)
    loc=hold.local(gate,now,goal,packet(q,i),packet(q,prior),frame)
    return loc,frame


def challenge(meta,q,t,goal,gate,room,mo,vis,source,seed):
    i=t//20
    incident=meta['source']+'#'+str(meta['action'])
    signal=mo[i-100:i+1]
    camera=vis[i-100:i+1]
    heartbeat=[(u,u) for u,_ in signal]
    where,frame=stamp(t,i-5,q,goal,gate,room,seed)
    past,_=stamp(t,i-10,q,goal,gate,room,seed)
    green=picture(t,seed+t,'normal')
    human=confirmation(t,incident,green)
    truth=judge(q,i,goal)
    rows=[]
    def add(kind,loc=where,speed=signal,view=camera,link=heartbeat,proof=green,person=human):
        flags=dict(position=loc['position'],heading=loc['heading'],still=hold.continuous(t,speed),
          clear=hold.continuous(t,view),link=hold.connected(t,link),panel=hold.normal(t,proof),
          confirmation=hold.confirmed(t,incident,proof,person))
        result=hold.review(flags)
        # This validity reference is assigned only after the hypothetical review.
        expected=bool(kind=='all_present' and truth['physical'])
        rows.append(dict(**meta,elapsed_ms=t,case=kind,**flags,**result,expected=expected,**truth,
                          arrival_estimate_deg=loc['estimate_deg'],geometry_deg=loc['fit_deg'],
                          geometry_pad=loc['pad_deg'],geo_age_ms=loc['age_ms'],geometry=loc['reason'],
                          repeat=proof['label'],image_ms=proof['stamp'],image_digest=proof['digest'],
                          confirmation_ms=person['stamp'] if person else None,
                          end_clear=view[-1][1],clear_samples=sum(int(bit) for _,bit in view),
                          measured_stopped=sum(int(bit) for _,bit in speed),now_stopped=speed[-1][1]))
    add('all_present')
    persisted=picture(t,seed+t,source)
    add('unresolved',proof=persisted,person=None)
    for state in ('alarm','unknown'):
        proof=picture(t,seed+t,state)
        add(state,proof=proof,person=confirmation(t,incident,proof))
    old_green=dict(green,stamp=t-600)
    add('stale_panel',proof=old_green,person=confirmation(t,incident,old_green))
    add('no_confirmation',person=None)
    add('wrong_action',person=dict(human,incident=incident+'-different'))
    add('other_frame',person=dict(human,digest='0'*64))
    add('before_image',person=dict(human,stamp=t-300))
    add('stale_localization',loc=past)
    curr=packet(q,i)
    wrong=packet(q,i-5)
    corrupted=(*wrong[:3],wrong[3]+math.radians(1.5))
    bias=hold.local(gate,t,goal,(*curr[:3],curr[3]+math.radians(1.5)),corrupted,frame)
    add('heading_conflict',loc=bias)
    add('motion_gap',speed=signal[:30]+signal[31:])
    add('heartbeat_loss',link=[(u,min(u,t-320)) for u,_ in heartbeat])
    add('link_dropout',link=[(u,None if u==t-1220 else u) for u,_ in heartbeat])
    # Each alternate view has a fresh bus with 0.5 s pre-roll before scoring.
    for scenario,elapsed in [('crossing',1100),('recent_exit',2400)]:
        view=vision(q[i-125:i+1],2500-elapsed)[-101:]
        add(scenario,view=[(u+t-2500,clear) for u,clear in view])
    return rows,frame['depth_mm']


def before(meta,source,goal,i,gate,room,seed):
    # Old moving approach, no chronology replacement for an actual pending incident.
    q=source[max(0,i-401):i]
    candidates=[]
    for j in range(len(q)-1,126,-1):
        verdict=judge(q,j,goal)
        if (verdict['true_mm']<=80 and verdict['true_deg']<=5 and verdict['last_500']
              and not verdict['true_still']):candidates.append(j)
    if not candidates:return dict(**meta,available=False)
    j=candidates[0]
    w=q[j-126:j+1]
    loc,_=stamp(2520,121,w,goal,gate,room,seed)
    measured=motion(w)[-101:]
    flags=dict(position=loc['position'],heading=loc['heading'],still=hold.continuous(2520,measured),
               clear=True,link=True,panel=True,confirmation=True)
    return dict(**meta,available=True,before_ms=20*(len(q)-1-j),
                **judge(w,126,goal),**flags,**hold.review(flags),current_stop=measured[-1][1])


def trace(job):
    root,row,room,expected,seed=job
    label=row['group']+'_'+row['name']
    folder=root/row['group']/row['name']
    raw=root/'延续'/(label+'.npz')
    original=folder/'trace.npz'
    event=folder/'review.json'
    journal=folder.with_name(row['name']+'.jsonl')
    files={str(p.relative_to(root)):digest(p) for p in (raw,original,event,journal)}
    need(all(expected[k]==v for k,v in files.items()),'source hash')
    log=json.loads(event.read_text())
    incident=json.loads(journal.read_text().splitlines()[-1])
    need(incident['kind']=='review' and incident['reason']==log['reason'],'source status')
    idx=incident['step']
    _,pt,h,inspect=log['tasks'][idx]
    need(inspect and len(log['replies'])==idx,'target')
    goal=(*pt,h)
    with np.load(raw,allow_pickle=False) as a:q=a['pose_rates']
    with np.load(original,allow_pickle=False) as a:plant=a['plant'][:,:13]
    i=incident['ms']//20
    np.testing.assert_array_equal(q[:31],plant[i-1:])
    need(q.shape==(1531,13) and np.isfinite(q).all(),'long hold')
    gate=GeometryGate(room)
    meta=dict(source=label,layout=row['scene'],model=row['model'],action=idx+1,original=log['reason'])
    early=before(meta,plant,goal,i,gate,room,seed)
    camera=vision(q,None);motion_flags=motion(q)
    original_state=log['checks'][-1]['predicted']
    rows=[];frames=[];dense=[]
    for t in TIMES:
        result,depth=challenge(meta,q,t,goal,gate,room,motion_flags,camera,original_state,seed)
        rows.extend(result);frames.append(depth)
    if row['scene']=='P46':
        for t in range(3000,30601,20):
            j=t//20
            loc,_=stamp(t,j-5,q,goal,gate,room,seed)
            flags=dict(position=loc['position'],heading=loc['heading'],
                still=hold.continuous(t,motion_flags[j-100:j+1]),
                clear=hold.continuous(t,camera[j-100:j+1]),link=True,panel=True,confirmation=True)
            decision=hold.review(flags)
            dense.append(dict(**meta,elapsed_ms=t,**loc,**decision,**judge(q,j,goal),
                       raw_only=bool(loc['raw_xy'] and loc['raw_angle'] and flags['still'] and flags['clear'])))
    return rows,frames,dense,early,files


def run(out,prior,mode):
    expected={str(Path(name)):value for value,name in
              (line.split(maxsplit=1) for line in (prior/'SHA256SUMS').read_text().splitlines())}
    need(digest(prior/'逐次.csv')==expected['逐次.csv'],'index')
    rooms={r['id']:r for r in layouts()}
    rows=[r for r in csv_read(prior/'逐次.csv') if r['review']=='1']
    jobs=[(prior,r,rooms[r['scene']],expected,17731+int(r['scene'][1:])) for r in rows]
    need(len(jobs)==18,'scope')
    with ProcessPoolExecutor(max_workers=6) as pool:items=list(pool.map(trace,jobs))
    tables={'逐项.csv':[r for trial,_,_,_,_ in items for r in trial],
            'P46逐拍.csv':[r for _,_,dense,_,_ in items for r in dense],
            '初停反例.csv':[e for _,_,_,e,_ in items]}
    z=np.array([f for _,frames,_,_,_ in items for f in frames])
    files={k:h for *_,d in items for k,h in d.items()}
    files.update({'逐次.csv':expected['逐次.csv'],'SHA256SUMS':digest(prior/'SHA256SUMS')})
    if mode=='run':
        out.mkdir()
        (out/'原件.json').write_text(json.dumps(files,ensure_ascii=False,indent=2)+'\n')
        with (out/'观测.npz').open('xb') as f:np.savez_compressed(f,depth_mm=z)
    elif mode=='verify':
        need(json.loads((out/'原件.json').read_text())==files,'mismatched originals')
        with np.load(out/'观测.npz',allow_pickle=False) as a:np.testing.assert_array_equal(z,a['depth_mm'])
    else:raise ValueError('mode')
    for file,values in tables.items():
        columns=list(dict.fromkeys(k for r in values for k in r))
        if mode=='run':
            with (out/file).open('x',encoding='utf-8-sig',newline='') as f:
                w=csv.DictWriter(f,fieldnames=columns)
                w.writeheader();w.writerows(values)
        else:
            expect=[{k:str(r[k]) if r.get(k) is not None else '' for k in columns} for r in values]
            need(csv_read(out/file)==expect,'changed '+file)
        print(mode,file,len(values),z.shape)


if __name__=='__main__':run(Path(sys.argv[1]),Path(sys.argv[2]),sys.argv[3])
