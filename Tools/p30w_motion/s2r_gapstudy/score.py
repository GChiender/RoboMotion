"""Independent reconstruction of arrival, visual and stop clocks."""
import sys, csv
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from unittest.mock import patch
from s2r_unified import check,long_check
from s2r_unified.audit import load,sha,require,save,old,end,ramp,PREV,parents
from . import drive
from s2r_unified import resume, resume_check
from contextlib import contextmanager
from .trial import JOBS,run,context,intervention,original

@contextmanager
def forward(s):
    with drive.scope(s),resume.settings():yield

def trial(job):
    base,s,k=job
    moving=k=='pauseC'
    b=base/'试验'/k/'4/ok'/s
    orig=parents()[s]
    ref=PREV/'试验/rx20/4/ok'/s
    path=ref/orig['source']
    f,=b.rglob('trace.npz')
    d=load(b/'单穿/设计.json')
    parent=load(ref/'单穿/设计.json')
    parent.pop('pairpath')
    with (forward(s) if moving else context(s,k)):
        require(d.pop('unified')==dict(**run.registration(),treatment=k),'different condition')
    require(d['d_clock']['profile']==k and not d['device'] and (base/'日志'/(s+'_'+k+'.log.rc')).read_text().strip()=='0','runtime')
    d['d_clock']['profile']='rx20'
    require(d==parent and sha(path)==orig['trace'],'baseline')
    info=drive.event(s,'imuGap') if moving else intervention(s,k)
    if moving:path=drive.baseline(s)
    start=info['first']
    if k=='rxGap':
        event=start+20_000_001
        reason='rx_imu'
        require(info['host_gap']>20_000_000 and info['board_gap']<=10_000_000,'receive gap')
    else:
        event=info['last']
        reason='board_'+info['channel']
        require(info['board_gap']>(10_000_000 if k in ('imuGap','pauseC') else 4_000_000) and info['host_gap']<=20_000_000,'board gap')
    i=(event+19_999_999)//20_000_000
    doc=load(f.with_name('review.json')); case=load(f.parent.parent/'case.json')
    require(not doc['issue'] and not doc['hit'] and doc['model']=='sr9' and
        doc['layout']==case['site']==s and case['decision']==sha(f.with_name('review.json'))
        and case['npz']==sha(f) and case['route_sha']==orig['route_sha'] and case['mode']==orig['mode']
        and doc['tasks']==load(path.with_name('review.json'))['tasks'],'trace')
    require(case['outcome']=='REVIEW' and doc['fault']==case['end']==reason and
        not doc['checks'] and len(doc['restarts'])==int(moving) and all(r[1]<20*i for r in doc['restarts']) and not load(next(b.rglob(s+'-contact.json')))['decisions'],'receipt')
    with np.load(f) as a: z={name:a[name] for name in ('observations','warm','mit','plant','command','requested')}
    v=z['observations']; state=z['plant']; n=len(v)
    require(n*20==case['ms'] and state.shape==(n,45) and z['mit'].shape==(n,16,6)
            and all(np.isfinite(x).all() for x in z.values()),'plant')
    cam,_=check.verify_images(b,'clean',s,f,doc,d)
    with patch.multiple(check,periods=long_check.lagged,setup=resume_check.setup if moving else check.setup):
        monitor=check.monitor(b,k if moving else 'clean',s,f,doc,v)
    require(cam['fault_ms'] is None and monitor['first_release']==3000 and monitor['alert_ms'] is None,'different fault')
    with np.load(path) as prior:
        require(np.array_equal(prior['warm'],z['warm']),'initial state')
        def change(name):
            a=prior[name];b=z[name];m=min(len(a),len(b))
            require(np.array_equal(a[:i],b[:i]),'early difference '+name)
            return old.first((a[:m]!=b[:m]).reshape(m,-1).any(axis=1))
        dc,dm,dp=map(change,('command','mit','plant'))
        baseline=prior['command'][i-1]
    with np.load(next(b.rglob('hold.npz'))) as h:
        active=(h['peak_xy'][160:160+n]>.01)|(h['peak_spin'][160:160+n]>.05)
    require(old.first(v[:,18])==i*20 and v[i:,18].all() and not v[i:,17].any()
        and not z['requested'][i:].any() and not active[-5:].any() and len(active)==n and (n-i)*20>=7600,'after revocation')
    quiet=end(active[i:])
    zero=ramp(z['command'],i)
    with np.load(next(b.rglob(s+'-body.npz'))) as a:q=a['q']
    m=min(n,1000)
    require(q.shape==(m*40+1,7) and np.array_equal(q[::40],np.vstack([z['warm'][-1,:7],state[:m,:7]])),'substep clock')
    positions=state[i-1:,:7] if moving else q[i*40:]
    if moving:require(baseline[0]>.11 and abs(baseline[2])<=.05 and abs(baseline[1])<=.05,'not forward')
    drift=np.linalg.norm(positions[:,:2]-positions[0,:2],axis=1)*1000
    w,x,y,r=positions[:,3:7].T
    yaw=np.unwrap(np.arctan2(2*(w*r+x*y),1-2*(r*r+y*y)))
    return dict(site=s,profile='drive' if moving else k,mode=orig['mode'],reason=reason,**info,notice_ns=event,
        reaction_ms=(i*20_000_000-event)/1e6,fault_ms=20*i,first_permit=old.first(v[:,17]),
        active=int(baseline.any()),vxy=float(np.linalg.norm(baseline[:2])),omega=float(baseline[2]),
        zero_ms=zero,quiet_ms=quiet,travel_mm=float(drift.max()),yaw_deg=float(np.rad2deg(abs(yaw-yaw[0]).max())),
        first_cmd=dc,first_mit=dm,first_plant=dp,checked=monitor['checked'],pairs=cam['pairs'],
        restarts=len(doc['restarts']),unknown=int(cam['first_unknown_ms'] is not None),
        source=f.relative_to(b).as_posix(),trace=sha(f),baseline=sha(path),route=case['route_sha'],rgb=cam['rgb_sha'],
        monitor=monitor['monitor'],camera=cam['clock_sha'],shape=orig['shape_sha256'])

def phases():
    grouped={}
    for kind in ('事件','收包间隔'):
        for a in original(kind):
            key=(kind,a['span'],a['channel'])
            items=grouped.setdefault(key,[])
            gap=int(a['host_gap'])
            # Uniform decision phase. A strict timeout is observable on an open interval.
            reach=min(max(gap-20_000_000,0),20_000_000)/20_000_000
            items.append((reach,int(gap>20_000_000),int(a['board_gap'])>(10_000_000 if key[2]=='imu' else 4_000_000)))
    result=[]
    for r in original('各段'):
        for kind,col in [('事件','board_bad'),('收包间隔','host_bad')]:
            items=grouped.get((kind,r['span'],r['lane']),[])
            require(len(items)==int(r[col]),'raw count')
            result.append(dict(kind=kind,span=r['span'],channel=r['lane'],events=len(items),
                elapsed_s=(int(r['end'])-int(r['start']))/1e9,
                expected_polled=sum(a[0] for a in items),timeout=sum(a[1] for a in items),board=sum(a[2] for a in items)))
    return result

def grade(source,dest):
    with ProcessPoolExecutor(6) as pool:
        data=list(pool.map(trial,[(source,*job) for job in JOBS]))
    with ProcessPoolExecutor(6) as pool:
        extra=list(pool.map(trial,[(source/'前进',*job) for job in drive.JOBS]))
    dest.mkdir()
    save(dest,'前进',extra)
    save(dest,'复核',data)
    save(dest,'相位',phases())
    data+=extra
    print('scored',len(data),sum(row['checked'] for row in data),len(set(r['shape'] for r in data)))
if __name__=='__main__':grade(*map(Path,sys.argv[1:]))
