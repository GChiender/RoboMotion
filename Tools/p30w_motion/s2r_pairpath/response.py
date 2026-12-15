"""Independent rerender, decision, body and causal stop checks for the acquisition study."""
from functools import lru_cache
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import sys
import numpy as np
from s2r_camloop import audit as old
from s2r_camloop.audit import require,load,sha,zone,geometry,csvrows
from s2r_camloop.report import save
from s2r_newaisle.closure import pose,bound
from s2r_waitstation.motion import inspect
from .window import profile,jobs,expired,pins,IDS
from .stages import MS,BASE,HERE

def end(active):
    a=np.flatnonzero(active)
    if len(a) and a[-1]+1==len(active):raise ValueError('unseen last bin')
    return int(20*(a[-1]+1)) if len(a) else 0

def ramp(commands,i):
    if not 0<i<len(commands):raise ValueError('fault')
    a=commands[i-1:-1];b=commands[i:]
    step=np.array([.02,.02,.04])
    if not np.array_equal(a+np.clip(-a,-step,step),b):raise ValueError('request after revocation')
    return end(np.any(b!=0,axis=1))

def trip(tag):
    a=profile(tag)
    lost=np.flatnonzero(expired(a))
    if not len(lost):return None
    k=int(lost[0])
    return int(a[k+1,0]),int(((a[k,1]-a[k,5]+230*MS)//(20*MS)+1)*20)

@lru_cache(None)
def previous():
    require(sha(old.HERE.parent/'SHA256SUMS')==BASE,'changed previous')
    return {r['site']:r for r in csvrows(old.HERE/'巡检/执行.csv') if r['profile']=='edge10'}

def evaluate(root,tag,s):
    prev=previous()[s]
    b=root/'试验'/tag/'4/ok'/s
    rc=root/'日志'/(s+'_'+tag+'.log.rc')
    require(rc.read_text().strip()=='0','simulation')
    f,=b.rglob('trace.npz')
    parent=old.HERE/'试验/edge10/4/ok'/s/prev['source']
    d=load(b/'单穿/设计.json')
    d0=load(old.HERE/'试验/edge10/4/ok'/s/'单穿/设计.json')
    require(d.pop('pairpath')==pins() and d['d_clock']['profile']==tag and d['device'] is False,'method')
    d['d_clock']['profile']='edge10'
    require(d==d0 and sha(parent)==prev['trace'],'configuration')
    review=f.with_name('review.json')
    doc=load(review)
    case=load(f.parent.parent/'case.json')
    require(case['mode']==prev['mode'] and case['site']==s==doc['layout'] and doc['model']=='sr9'
            and case['npz']==sha(f) and case['decision']==sha(review) and doc['hit'] is None and doc['issue'] is None
            and case['route_sha']==prev['route_sha'] and doc['tasks']==load(parent.with_name('review.json'))['tasks'],'run evidence')
    tape={tag:profile(tag)}
    with patch.object(old,'sequence',tape.__getitem__):cam,c=old.camera(b,f,tag,doc,d)
    z={}
    keys=['plant','command','observations','mit','requested','warm']
    with np.load(f) as r:
        for k in keys:z[k]=r[k]
    v=z['observations'];cmd=z['command'];n=len(v);state=z['plant']
    require(n*20==case['ms'] and state.shape==(n,45) and z['mit'].shape==(n,16,6)
            and all(np.isfinite(q).all() for q in z.values()),'nonfinite input')
    room=d['cases'][d['jobs'][0][0]]['cfg']['maps'][s]
    contact,=b.rglob(s+'-contact.json')
    shaft,=b.rglob(s+'-shaft.json')
    e=load(contact)
    receipts=e['decisions']
    require(e['device'] is False and e['mode']==case['mode'],'simulation')
    visits=[]
    checks=doc['checks']
    pending_station=pending_ms=pending_photo=None
    if receipts and receipts[-1]['reason']=='pending':
        entry=receipts[-1];snap=checks[-1];last=doc['events'][-1]
        pending_station=entry['slot'];pending_ms=entry['captured']
        pending_photo=sha(f.with_name(f'station{pending_station}.png'))
        require(trip(tag) is not None and pending_ms<trip(tag)[1]<=last['ms']
            and pending_station==snap['station']==len(receipts) and pending_ms==snap['ms']
            and pending_photo==old.oldphoto(s,pending_station)
            and snap['action_id']==entry['action']==last['action_id']
            and entry['vote']==snap['predicted']==snap['expected']=='normal'
            and not entry['allow'] and last['local_fault']=='image_deadline'
            and not last['done'] and not any(x['id']==entry['action'] for x in doc['replies']),
            'unaccounted pending capture')
        receipts,checks=receipts[:-1],checks[:-1]
    for r,w,snap,hold in zip(receipts,load(shaft),checks,inspect(z,doc,receipts),strict=True):
        k=r['slot'];goal=doc['tasks'][r['step']]
        shot=f.with_name(f'station{k}.png')
        require(bound(goal,k,room['points'][k-1]) and k==w['station']==snap['station']
            and r['action']==w['action']==snap['action_id'] and r['captured']==w['capture']==snap['ms']
            and r['decision']==w['decision'] and r['allow'] and r['reason']==w['reason']=='matched'
            and r['vote']==snap['predicted']==snap['expected']=='normal' and sha(shot)==old.oldphoto(s,k),'unverified station')
        mm,deg=pose(state[r['decision']//20-1],goal[1],goal[2])
        visits.append(dict(site=s,profile=tag,station=k,photo=sha(shot),at=r['captured'],ack=r['decision'],
             error_mm=mm,error_deg=deg,within=int(mm<=80 and abs(deg)<=5),**hold))
    hold,=b.rglob('hold.npz');body,=b.rglob(s+'-body.npz')
    with np.load(hold) as h:
        active=(h['peak_xy'][160:160+n]>.01)|(h['peak_spin'][160:160+n]>.05)
    with np.load(body) as fbody:q=fbody['q']
    require(n>=1000 and doc['start']==c['at'] and q.shape==(40001,7) and
        np.array_equal(q[::40],np.vstack([z['warm'][-1,:7],state[:1000,:7]])),'exposure period')
    exposure=zone.evidence(*zone.series(q,c),active[:1000],cmd[:1000].any(axis=1))
    exposure.update(gap_mm=geometry(q,c)[1],site=s,profile=tag)
    with np.load(parent) as orig:
        require(np.array_equal(z['warm'],orig['warm']),'changed initial conditions')
        def difference(k):
            a,b1=z[k],orig[k]
            steps=min(len(a),len(b1),1000)
            return old.first((a[:steps]!=b1[:steps]).reshape(steps,-1).any(axis=1))
        dh=[difference(k) for k in ('command','mit','plant')]
    done=case['outcome']=='COMPLETED'
    expect=trip(tag)
    reason=case['end']
    seq=zero=quiet=shift=spin=stage=mm=deg=None
    if expect is None:
        require(done and reason=='complete' and not doc['fault'] and case['acks']==case['n'] and
            [r['station'] for r in visits]==[1,2,3] and cam['fault_ms'] is None,'unexpected early stop')
        mm,deg=pose(state[-1],room['start'],0)
    else:
        seq,onset=expect
        i=onset//20
        require(not done and case['outcome']=='REVIEW' and reason=='image_deadline' and onset==cam['fault_ms']
            and np.all(v[i:,18]) and not v[i:,17].any() and not z['requested'][i:].any() and not active[-5:].any(),'unclosed fault')
        stage=int(v[i,1])
        zero=ramp(cmd,i);quiet=end(active[i:])
        shift=float(np.max(np.linalg.norm(state[i:,:2]-state[i-1,:2],axis=1)))*1000
        qw,qx,qy,qz=state[i-1:,3:7].T
        yaw=np.unwrap(np.arctan2(2*(qw*qz+qx*qy),1-2*(qy*qy+qz*qz)))
        spin=float(np.rad2deg(max(abs(yaw-yaw[0]))))
    restarts=doc['restarts']
    require(len(restarts)==1,'unexpected recovery count')
    passed=int(done and mm<=80 and abs(deg)<=5 and all(r['within'] for r in visits)
        and exposure['exposure_ok'] and exposure['stop_ok'] and exposure['gap_mm']>0 and not (v[:,13:15]==2).any())
    row=dict(site=s,profile=tag,mode=case['mode'],shape_sha256=prev['shape_sha256'],route_sha=case['route_sha'],
      source=f.relative_to(b).as_posix(),trace=sha(f),parent_trace=prev['trace'],pose=sha(body),peaks=sha(hold),
      complete=int(done),qualified=passed,reason=reason,end_ms=case['ms'],steps=case['n'],acks=case['acks'],visits=len(visits),
      pending_station=pending_station,pending_ms=pending_ms,pending_photo=pending_photo,
      shift_ms=int(tag=='rx20p14')*14,home_mm=mm,home_deg=deg,late_seq=seq,step_at_fault=stage,zero_ms=zero,quiet_ms=quiet,
      travel_mm=shift,yaw_deg=spin,alarm_prior_ms=prev['first_alarm_ms'],block_ms=restarts[0][0],resume_ms=restarts[0][1],
      first_cmd=dh[0],first_mit=dh[1],first_plant=dh[2],**cam)
    return row,exposure,visits

def worker(job):
    try:return evaluate(*job)
    except Exception as exc:raise ValueError(job[1:]) from exc

def collect(dest,root):
    with ProcessPoolExecutor(8) as pool:results=list(pool.map(worker,[(root,p,s) for p,s in jobs()]))
    runs=[r for r,e,v in results];visits=[a for r,e,v in results for a in v]
    crossings=[e for r,e,v in results]
    dest.mkdir()
    save(dest,'执行',runs);save(dest,'横穿',crossings);save(dest,'到站',visits)
    print('MATCH',len(runs),sum(r['complete'] for r in runs),len(visits),sum(r['pixels'] for r in runs))
if __name__=='__main__':collect(Path(sys.argv[1]),Path(sys.argv[2]) if len(sys.argv)>2 else HERE)
