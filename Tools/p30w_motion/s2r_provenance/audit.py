"""Verify the frozen simulation, reconstruct timestamps and vetoes from delivered evidence,
then score simulated motion. No post-release veto is credited."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import sys
import numpy as np
from . import trials,supplement,extension,window,fixture,stereo,guard
from .trials import m,verify,csv_out,read
from s2r_dispatch.collate import require,load,sha,write

def check_visual(w,info):
    local,eyes,points=w['local'],w['reference'],w['corners']
    require(len(points)==len(eyes) and (np.diff(eyes[:,0])>0).all(),'ordering')
    gate=guard.Gate(w['center'])
    log=[]
    k=0
    alarm=None
    for packet in local:
        t=int(packet[0])
        aux=None
        if k<len(eyes) and eyes[k,0]==t:
            aux=fixture.decode(eyes[k,1:],'pair',points[k])
            k+=1
        verdict=gate.step(t,fixture.decode(packet[1:7],'odometer',packet[7:].tolist()),aux)
        if verdict and alarm is None:alarm=t
        log.append([t,gate.seen,int(bool(verdict)),gate.error if gate.error is not None else -1,
                gate.average if gate.average is not None else -1])
    require(np.array_equal(log,w['checks']) and len(eyes)==k and (alarm,gate.fault,gate.seen)==(
        info['alarm'],info['reason'],info['observations']),'decision mismatch')
    return np.asarray(log)

def projections(w,q,info,onset,maps):
    clock=np.arange(len(q))*20-3180
    center=np.array(maps[info['site']]['size'])/2
    require(np.array_equal(w['center'],center) and np.array_equal(w['local'][:,0],clock),'origin')
    k=np.arange(0,len(q)-3,2)
    case=info['method']
    if case=='ref_loss':k=k[clock[k]<onset]
    pose=q[k,:7].copy()
    eyes=w['reference']
    require(np.array_equal(eyes[:,0],clock[k]+60) and np.array_equal(eyes[:,2],clock[k]),'exposure')
    if case=='cofreeze':pose[clock[k]>=onset]=q[(onset+3180)//20,:7]
    uv=fixture.noisy(stereo.project(center,pose),np.random.default_rng(info['seed']),.10)
    if case=='occluded':uv[clock[k]>=onset,0,0,:]=-1
    require(np.array_equal(uv,w['corners']),'corner projection')
    return len(k)

def crosscheck(p,wrap,z):
    with np.load(p/'window.npz') as a:log=a['checks']
    require(sha(p/'window.npz')==wrap['proof'],'window evidence')
    ob=z['observations']
    require(np.array_equal(log[159:-1,1:3],ob[:,2:4]),'meter')
    gate=window.Pending(wrap['digits'])
    alarm=None
    for t,x,y,active,since,checked,rejected in log:
        result=gate.step(int(t),(x,y),bool(active),int(since) if since>=0 else None)
        require(bool(result)==bool(rejected) and gate.checked==bool(checked),'pending')
        if result and alarm is None:alarm=int(t)
    require(alarm==wrap['when'] and gate.fault==wrap['veto'],'record')
    for k in np.flatnonzero(log[:,5]):
        if k>0 and log[k-1,6]:continue
        a=int(log[k,0])//20
        require(a>=100 and bool(ob[a-1,7]) and int(ob[a-1,8])==int(log[k,4]),'clearance')
        unique=len(set((round(float(x),wrap['digits']),round(float(y),wrap['digits'])) for x,y in ob[a-100:a+1,2:4]))
        require((unique==1)==bool(log[k,6]),'window recount')

def single(job):
    root,base,maps,cam,period,wrap=job
    dig=wrap.get('digits',0)
    item=wrap['data'] if dig else wrap
    s,d,v=item['site'],item['model'],item['method']
    rec=item['entry'];r=rec['row']
    work=root/v
    require(load(work/f'{s}_{d}.json')==item and (s,d)==(r['site'],r['model']),'run identity')
    p=work/'45'/rec['trial']/r['folder']
    normal=v=='clean'
    orig=base/('视场' if int(s[1:])<91 else '新图/lens')/'45/normal' if normal else base/'同长对照/240/45/common'
    old=orig/r['folder']
    prev=load(old/'monitor.json')
    require(r['onset']==prev['onset'],'trigger')
    before=prev['release']
    with verify.calibration('late'):
        if normal:
            info,acks,resets,photos=m.score.single((work,maps,cam,45,rec,period))
        else:
            with m.mount.mount(45):
                info,acks,resets=m.records.check((work/'45',maps,cam,'持续检查',rec))
            photos=[]
    tag=dict(method=v,digits=dig,deg=45)
    for group in (acks,resets,photos):
        for entry in group:entry.update(tag)
    values=dict(site=s,model=d,**tag,reason=r['reason'],review=info['review_ms'],onset=r['onset'],
        old_release=before,release=r['release'],alarm=item['alarm'],cause=item['reason'],
        window=wrap.get('when'),veto=wrap.get('veto'),strict=info.get('strict'),steps=len(acks),
        resumes=len(resets),photos=len(photos),distance_m=info.get('distance_m'),home_mm=info.get('home_mm'),
        clearance_m=info.get('clearance_m'),steps_failed=info['invalid_steps'],end_ms=info['end_ms'],
        prior_trace=prev['trace'],trace=r['trace'],proof=item['proof'])
    require(item['proof']==sha(p/'witness.npz'),'measurement evidence')
    current=p/load(p/'result.json')['name']/'trace.npz'
    prior=old/load(old/'result.json')['name']/'trace.npz'
    require(sha(prior)==prev['trace'] and sha(current)==r['trace'],'tracking')
    with np.load(current) as z,np.load(prior) as y,np.load(p/'witness.npz') as w:
        log=check_visual(w,item)
        if dig:crosscheck(p,wrap,z)
        legitimate=[a for a in [item['alarm'],wrap.get('when')] if a is not None and v!='legacy']
        first=min(legitimate,default=None)
        cmd=z['command']
        target=z['requested']
        if first is not None:
            require(info['review_ms'] is not None and info['review_ms']<=first and
                not cmd[first//20:].any() and not target[first//20:].any(),'late or active veto')
        same=first is None or (before is not None and first>before)
        n=len(cmd) if same else first//20
        if same:require(len(cmd)==len(y['command']),'run length')
        for field in ('plant','command','requested','observations','mit','torques'):
            require(np.array_equal(y[field][:n],z[field][:n]),'control history '+field)
        require(np.array_equal(y['warm'],z['warm']),'warm state')
        ob=z['observations']
        loc=w['local']
        require(np.array_equal(ob[:,0],loc[159:-1,0]) and np.allclose(
            ob[:,2:4],loc[159:-1,7:],atol=.000500001,rtol=0),'quantization')
        q=np.vstack([z['warm'],z['plant'][:,:13]])
        nvis=projections(w,q,item,r['onset'],maps)
        up=log[:,0]<=(before if before is not None else log[-1,0])
        peak=log[up,4].max()*1000
        values.update(ticks=len(q),pairs=nvis,peak_mean_mm=peak,identical=int(same),
                      veto_ms=first,delay_ms=None,prevented=None,shift_mm=None,release_mm=None,
                      nonzero=None,request_xy=None,command_xy=None,command_yaw=None)
        if not normal:
            onset=r['onset']
            k=onset//20
            stop=before//20
            require(before is not None and y['command'][stop].any(),'paired old failure')
            shift=np.linalg.norm(y['plant'][stop-1,:2]-y['plant'][k-1,:2])*1000
            prevented=first is not None and first<=before
            require((r['release'] is None)==prevented and (not prevented or not cmd[k:].any()),'credit')
            if not prevented:require(r['release']==before and cmd[stop].any(),'expected release')
            values.update(delay_ms=first-onset if first is not None else None,prevented=int(prevented),
                shift_mm=shift,release_mm=info['restart_mm'],nonzero=int(cmd[k:].any()),
                request_xy=np.linalg.norm(target[k:,:2],axis=1).max(),
                command_xy=np.linalg.norm(cmd[k:,:2],axis=1).max(),command_yaw=abs(cmd[k:,2]).max())
    return values,acks,resets,photos

def jobs(src,base,maps,cam,period):
    work=[]
    for name,kind in [('冻结','fault'),('典型','clean'),('恢复','window'),('扩展','extended')]:
        home=src/name
        design=load(home/'冻结.json')
        rows=load(home/'运行.json')
        file=str(Path(guard.__file__).relative_to(m.g.ROOT))
        code=supplement.files() if kind=='window' else trials.files()
        oldguard=trials.PLAN.with_name('frozen_guard.py')
        if design['code'].get(file)!=code[file]:
            require(kind!='extended' and sha(oldguard)=='2dd35e52dc505dfa47c0a1a66c96020d7559f58243847cece93da778e136742e'
                 and code[file]=='84c61be162ba9692629e624cf854b26b44eb5c8a3eafbf3d61f6b629720e9bd0','unapproved replay revision')
            code[file]=sha(oldguard)
        if kind=='extended':code=extension.files();grid=extension.jobs(maps)
        else:grid=[(k,*a) for k in [3,4] for a in supplement.grid()] if kind=='window' else trials.grid(kind)
        require(design['code']==code and design['previous']==trials.PRIOR and
            design['frozen_world']==m.files('late') and [list(a) for a in grid]==design['jobs'],'source version')
        for job,a in zip(grid,rows,strict=True):
            rec=a.get('data',a)
            require((rec['site'],rec['model'],rec['method'])==job[-3:],'design')
            folder=home
            if kind in ('window','extended'):
                require(a['digits']==job[0],'quantum')
                folder=home/str(job[0])
            work.append((folder,base,maps,cam,period,a))
    return work

def main(data,src,cam,prior,base,dest,n,out=None):
    maps,meta=trials.inputs(data,src,cam,prior,base)
    work=jobs(dest,base,maps,cam,meta['noise_ticks'])
    with ProcessPoolExecutor(n) as pool:
        checked=list(pool.map(single,work))
    out=out or dest/'全量复核'
    out.mkdir()
    for i,label in enumerate(['任务','回执','复位','点检']):
        rows=[r for a in checked for r in (a[:1] if i==0 else a[i])]
        csv_out(out/(label+'.csv'),rows)
        print(label,len(rows),flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:7]),int(sys.argv[7]),Path(sys.argv[8]) if len(sys.argv)>8 else None)
