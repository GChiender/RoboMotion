"""Check the ns boundary separately, including identical controls up to the injected callback."""
from pathlib import Path
import sys
from concurrent.futures import ProcessPoolExecutor
from unittest.mock import patch
import numpy as np
from s2r_unified import run,check,long_check,resume,resume_check,audit
from s2r_unified.audit import old,require,sha,load,save,end,ramp
from .grade import profile
from .boundary import setup
from .trial import JOBS,MS

def score(job):
    base,s,k,extra=job
    parent=base/('迟到' if extra else '整拍')
    rel=Path('试验')/k/'4/ok'/s
    b=parent/rel
    f,=b.rglob('trace.npz')
    f0,=(base/rel).rglob('trace.npz')
    d=load(b/'单穿/设计.json')
    orig=load(base/rel/'单穿/设计.json')
    reference=orig.pop('unified')
    candidate=d.pop('unified')
    require(d==orig and not d['device'] and (parent/'日志'/(s+'_'+k+'.log.rc')).read_text().strip()=='0','case')
    clock=profile('rx20').copy()
    require(clock[350,0]==357 and clock[350,4]==35_250_966_000,'time')
    clock[350,4]=35_260_000_000+extra
    def changed(tag):
        require(tag=='rx20','source')
        return clock
    with setup(s,k,extra),resume.settings(),patch.object(audit,'registration',run.registration),            patch.multiple(check,setup=resume_check.setup,periods=long_check.lagged,profile=changed):
        require(candidate==dict(**run.registration(),treatment=k),'parameters')
        delta=candidate.pop('boundary_check')
        require(candidate==reference and delta['delay_ns']==extra,'profile')
        if not extra:return audit.score(parent,s,k)[0]
        case=load(f.parent.parent/'case.json')
        doc=load(f.with_name('review.json'))
        require(case['npz']==sha(f) and case['decision']==sha(f.with_name('review.json')) and
            case['outcome']=='REVIEW' and case['site']==doc['layout']==s and
            case['route_sha']==load(f0.parent.parent/'case.json')['route_sha'] and
            not doc['checks'] and doc['issue'] is None and doc['hit'] is None and doc['model']=='sr9' and
            doc['fault']==case['end']=='image_deadline' and len(doc['restarts'])==1 and
            not load(next(b.rglob(s+'-contact.json')))['decisions'],'receipt')
        cam,_=check.verify_images(b,k,s,f,doc,d)
        with np.load(f) as z:v=z['observations'];cmd=z['command'];state=z['plant'];req=z['requested'];mit=z['mit']
        mon=check.monitor(b,k,s,f,doc,v)
    n=len(v);i=35260//20
    require(cam['fault_ms']==35260 and mon['alert_ms'] is None and mon['first_release']==3000 and
        case['ms']==n*20 and state.shape==(n,45) and mit.shape==(n,16,6) and
        all(np.isfinite(x).all() for x in (state,mit,cmd,req,v)) and
        not v[:i,18].any() and v[i:,18].all() and not v[i:,17].any() and
        not req[i:].any() and (n-i)*20>=7600,'denied')
    with np.load(f0) as p,np.load(f) as r:
        for key in ('command','requested','plant','mit'):
            np.testing.assert_array_equal(p[key][:i],r[key][:i])
        np.testing.assert_array_equal(p['warm'],r['warm'])
    with np.load(next(b.rglob('hold.npz'))) as h:
        active=(h['peak_xy'][160:160+n]>.01)|(h['peak_spin'][160:160+n]>.05)
    require(len(active)==n and not active[-5:].any(),'still')
    q=state[i-1:,:7]
    w,x,y,z=q[:,3:7].T
    a=np.unwrap(np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z)))
    return dict(site=s,mode=case['mode'],terminal=case['end'],fault_ms=35260,seq=357,end_ns=clock[350,4],
        active=int(cmd[i-1].any()),vxy=float(np.linalg.norm(cmd[i-1,:2])),omega=float(cmd[i-1,2]),
        zero_ms=ramp(cmd,i),last_ms=end(active[i:]),travel_mm=float(np.max(np.linalg.norm(q[:,:2]-q[0,:2],axis=1))*1000),
        yaw_deg=float(np.rad2deg(abs(a-a[0])).max()),checked=mon['checked'],pairs=cam['pairs'],source=f.relative_to(b).as_posix(),
        trace=sha(f),baseline=sha(f0),rgb_sha=cam['rgb_sha'],monitor=mon['monitor'],clock_sha=cam['clock_sha'])
def main(base,dest):
    jobs=[(base,s,k,1) for s,k in JOBS]+[(base,s,k,0) for s,k in JOBS if s in ('V702','V703')]
    with ProcessPoolExecutor(6) as pool:rows=list(pool.map(score,jobs))
    dest.mkdir()
    save(dest,'迟到',rows[:32]);save(dest,'整拍',rows[32:])
    print('late',sum(r['active'] for r in rows[:32]),'on time',sum(r['complete'] for r in rows[32:]))
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
