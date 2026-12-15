"""Recompute four sealed P30W switch intervals, with no post-switch packet inside the solver."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
import csv,hashlib,shutil,sys
import numpy as np

if __package__:
    from . import rebuild_lib as lib,rebuild_cut as cut
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    import rebuild_lib as lib,rebuild_cut as cut

KIT='a4e53a75d80ffdf87f626f09cba1f0c64e0f96475dbf7f3bdf149b03f44feb9c'
PREFIX='原厂策略闭环/收尾对齐01/分支/'
MS=1_000_000
# The first three wheel holds in the master precede the four main manual turns.
ORDINALS=(4,5,6,7)
METHODS=('predict','zero_offset')
CHANNELS=('','_mit','_contacts')

CHILD="""
from pathlib import Path
import numpy as np
from s2r_contactfit import settle as s
assert not Path('实验/P30W_仿真训练').exists()
assert not list(Path('.').glob('实验/**/*.npz'))
with np.load('prefix.npz',allow_pickle=False) as z:h=dict(z)
at=int(h.pop('at'))
assert all(len(a)==20 for a in h.values())
actor=s.world()
names=list(actor.actor.driver.walk.names)
source=[a+'_'+b+'_joint' for a in ('FL','RL','FR','RR') for b in ('hip','thigh','calf','foot')]
order=np.array([source.index(x) for x in names])
out={'names':names,'clock':at+np.arange(66)*20000000}
for key,bias in [('predict',-.003),('zero_offset',0.)]:
    v,t,c,clip,meta=s.b.forecast(actor.world,h,at,order,names,bias,actor.delay[:,0],2600)
    out[key]=v
    out[key+'_mit']=t
    out[key+'_contacts']=c
with open('/run/result/result.npz','xb') as f:np.savez_compressed(f,**out)
"""


def extract(p,d):
    names=[a+'_'+b+'_joint' for a in ('FL','RL','FR','RR') for b in ('hip','thigh','calf','foot')]
    p.require(d['joint_names'].tolist()==names,'joint order')
    p.require(d['target_fields'][:6].tolist()==['position','velocity','effort','stiffness','damping','max_effort'],'MIT order')
    streams={k:(d[tag+'send_ns'],d[tag+'mono_ns']) for k,tag in
             [('imu','raw_imu_'),('state',''),('target','raw_target_')]}
    u=d['raw_target'];v=u[:,3::4,4]
    p.require(np.all(v==v[:,0,None]),'wheel modes')
    itr=np.flatnonzero((v[1:,0]==5)&(v[:-1,0]==3))+1
    p.require(len(itr)>=max(ORDINALS),'switch count')
    tables={k:d[k] for k in ('q','dq','state_num','err_num','raw_imu')}
    cases=[]
    for event,idx in enumerate(ORDINALS,1):
        j=itr[idx-1]
        clock,host=streams['target']
        at=int(clock[j]);arrival=int(host[j])
        p.require(0<at-clock[j-1]<=4*MS and (u[j,3::4,1]==0.).all(),'wheel switch')
        for strict in (False,True):
            xs={'at':np.asarray(at)}
            trace={}
            for k,(t,m) in streams.items():
                i=cut.prefix_ids(t,m,at,arrival,strict)
                xs[k+'_board_ns']=t[i]
                trace[k]=dict(first=int(i[0]),last=int(i[-1]),age_ns=int(at-t[i[-1]]),
                         latest_arrival_minus_trigger_ns=int(m[i[-1]]-arrival))
                if k=='imu':xs[k]=tables['raw_imu'][i]
                if k=='target':xs[k]=u[i,:,:6]
                if k=='state':
                    q=np.zeros((20,16,7))
                    for n,field in [(0,'q'),(1,'dq'),(5,'state_num'),(6,'err_num')]:
                        q[:,:,n]=tables[field][i]
                    xs[k]=q
            p.require(cut.validate(xs),'input contract')
            cases.append((xs,dict(event=event,ordinal=idx,packet=int(j),at=at,
                observed=arrival,strict=strict,inputs=trace)))
    return cases


def run(p,kit,manifest,base,case,missing=None):
    xs,summary=case
    base.mkdir()
    work=base/'root';out=base/'out'
    work.mkdir();out.mkdir()
    if missing!='package':
        p.supplement(kit,manifest,work)
    rows=[] if missing=='package' else manifest['rows'].copy()
    if missing and missing!='package':
        skip,=[r for r in rows if r['path'].endswith(missing)]
        rows.remove(skip)
        (work/skip['path']).rename(base/'omitted')
    prefix=work/'prefix.npz'
    with prefix.open('xb') as f:np.savez_compressed(f,**xs)
    rows.append(p.record(prefix,'prefix.npz'))
    p.verify_tree(work,rows)
    child=lib.launch(p,work,out,CHILD)
    p.verify_tree(work,rows)
    if missing:
        reason='No module named \'s2r_contactfit\'' if missing=='package' else missing
        p.require(child.returncode!=0 and reason.encode() in child.stderr and not (out/'result.npz').exists(),
                  'negative '+str(missing)+child.stderr.decode()[-850:])
        return dict(omitted=missing,exit=child.returncode,error=child.stderr.decode().splitlines()[-1])
    p.require(child.returncode==0,'solver '+child.stderr.decode()[-1200:])
    path=out/'result.npz'
    p.require(list(out.iterdir())==[path] and path.resolve()==path,'output files '+repr(list(out.iterdir())))
    with np.load(path,allow_pickle=False) as z:
        p.require(set(z.files)=={'names','clock',*(k+x for k in METHODS for x in CHANNELS)},'output keys')
        p.require(cut.exact(z['clock'],np.arange(66)*20*MS+summary['at']),'fixed horizon')
        for k in METHODS:
            for tag,shape in zip(CHANNELS,[(66,42),(65,16,6),(2600,)]):
                v=z[k+tag];p.require(v.shape==shape and np.isfinite(v).all(),'solver shape')
    print('event',summary['event'],'both clocks',summary['strict'],p.sha(path),flush=True)
    return dict(summary,input_sha256=p.sha(prefix),output_sha256=p.sha(path)),path


def source(p,backup,index,key):
    row=index[key]
    path=Path('.仿真对象')/p.relative(row['destination']).name
    return p.check_file(backup,dict(row,path=str(path)))


def csv_rows(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))


def angles(q):
    x,y,z,w=q.T
    return np.degrees(np.unwrap(np.arctan2(2*(w*z+x*y),w*w+x*x-y*y-z*z)))


def camera(t,v,pair):
    q=v[:,[4,5,6,3]].copy()
    q/=np.linalg.norm(q,axis=1)[:,None]
    heading=angles(q)
    turn=[]
    for item in pair:
        us=np.array([int(item['t0']),int(item['t1'])])
        if not t[0]<=us[0]<us[1]<=t[-1]:raise ValueError('camera window')
        a,b=np.interp(us-t[0],t-t[0],heading)
        turn.append(float(b-a))
    return dict(camera0=turn[0],camera2=turn[1],turn=float(np.mean(turn)),
        imu_mae=float(np.mean(abs(turn-np.array([float(r['imu']) for r in pair])))),
        vis_mae=float(np.mean(abs(turn-np.array([float(r['angle']) for r in pair])))))


def rmse(x):return float(np.mean(x*x)**.5)


def score(p,event,method,summary,predicted,ref,pair,archive):
    key='e%d_'%event
    t=ref[key+'time'];n=len(t)
    p.require(n in (30,66) and cut.exact(predicted['clock'][:n],t) and
              cut.exact(predicted['names'],ref['axis_names']),'clock or axes')
    diff={}
    for tag,field,count in zip(CHANNELS,('state','commands','contacts'),(n,n-1,(n-1)*40)):
        actual=predicted[method+tag][:count]
        stored=ref[key+method+tag]
        diff[field]=dict(n=count,identical=cut.exact(actual,stored),
            max_abs=float(abs(actual-stored).max()),sha256=hashlib.sha256(actual.tobytes()).hexdigest())
    v=predicted[method][:n]
    data=camera(t,v,pair)
    windows=[]
    for ms in [200,1000]:
        end=ms//20+1
        if n<end:continue
        s=slice(1,end)
        delta=np.column_stack([v[:,10:22],v[:,38:42]])-ref[key+'truth']
        rate=v[:,7:10]-ref[key+'imu'][:,3:6]
        estimates=dict(ms=ms,leg_rmse=rmse(delta[s,:12]),wheel_rmse=rmse(delta[s,12:]),
            gyro_x=rmse(rate[s,0]),gyro_y=rmse(rate[s,1]),gyro_z=rmse(rate[s,2]))
        if not summary['strict']:
            row,=[r for r in archive['分窗'] if int(r['event'])==event and r['method']==method and int(r['ms'])==ms]
            p.require(all(abs(float(row[k])-a)<1e-12 for k,a in estimates.items()),'sensor errors')
            axes=[r for r in archive['逐轴'] if int(r['event'])==event and r['method']==method and int(r['ms'])==ms]
            p.require(len(axes)==16,'axis count')
            for i,r in enumerate(axes):
                p.require(r['axis']==predicted['names'][i] and abs(float(r['rmse'])-rmse(delta[s,i]))<1e-12
                        and abs(float(r['worst'])-abs(delta[s,i]).max())<1e-12,'joint error')
        windows.append(estimates)
    stored,=[r for r in archive['收尾'] if int(r['event'])==event and r['method']==method]
    p.require(int(stored['start_ns'])==summary['at'] and int(stored['horizon_ms'])==(n-1)*20,'window')
    if not summary['strict']:
        p.require(all(x['identical'] for x in diff.values()),'trace mismatch')
        p.require(all(abs(float(stored[k])-x)<1e-12 for k,x in data.items()),'angle mismatch')
    return dict(**data,observed_imu=float(stored['imu']),observed_visual=float(stored['visual']),
        window_ms=(n-1)*20,trace=diff,errors=windows)


def truth(p,d,ref,event):
    key='e%d_'%event
    t=ref[key+'time']
    axes=[list(d['joint_names']).index(n) for n in ref['axis_names']]
    def lookup(tag,age):
        stream=d[tag+'send_ns'];i=stream.searchsorted(t,'right')-1
        p.require(i.min()>=0 and (t-stream[i]).max()<=age*MS,'age')
        return i
    i=lookup('',4)
    x=np.column_stack([d['q'][i][:,axes[:12]],d['dq'][i][:,axes[12:]]])
    p.require(cut.exact(x,ref[key+'truth']) and
        cut.exact(d['raw_imu'][lookup('raw_imu_',10)],ref[key+'imu']) and
        cut.exact(d['raw_target'][lookup('raw_target_',4)][:,axes,:6],ref[key+'real']),'truth mismatch')
    return len(t)


def audit(p,backup,master,sim,manifest,results):
    keys=[PREFIX+f for f in ('D1.npz','D2.npz','输入.json','收尾.csv','分窗.csv','逐轴.csv')]
    keys+=['视觉/转向约束01/'+batch+'/逐侧.csv' for batch in ('D1','D2')]
    sources={k:source(p,backup,sim,k) for k in keys}
    archive={s:csv_rows(sources[PREFIX+s+'.csv']) for s in ('收尾','分窗','逐轴')}
    proof=p.read(sources[PREFIX+'输入.json'])
    programs=['s2r_contactfit/settle.py','s2r_contactfit/brake.py','s2r_horizon/tail.py']
    current={r['path']:r['sha256'] for r in manifest['rows']}
    p.require(proof['program']==[current['Tools/p30w_motion/'+s] for s in programs],'solver code')
    pairs={}
    refs={}
    for item in proof['records']:
        batch=item['batch']
        vision=sources['视觉/转向约束01/'+batch+'/逐侧.csv']
        recipe=sources[PREFIX+batch+'.npz']
        p.require(p.sha(recipe)==item['trace'] and p.sha(vision)==item['camera'],'reference chain')
        pairs[batch]=csv_rows(vision)
        with np.load(recipe,allow_pickle=False) as z:refs[batch]=dict(z)
    # Never mount the reference files. They are available only to this evaluator.
    truth_samples=0
    with np.load(master,allow_pickle=False) as z:
        raw={k:z[k] for k in ['joint_names','send_ns','q','dq','raw_imu_send_ns','raw_target_send_ns',
                              'raw_target','raw_imu']}
        for meta,path in results:
            e=meta['event'];batch='D1' if e<3 else 'D2'
            if not meta['strict']:truth_samples+=truth(p,raw,refs[batch],e)
            pair=sorted([r for r in pairs[batch] if r['phase']=='tail' and int(r['event'])==e],key=lambda r:r['camera'])
            p.require([r['camera'] for r in pair]==['video0','video2'],'camera pair')
            with np.load(path,allow_pickle=False) as pred:
                for key in METHODS:
                    meta[key]=score(p,e,key,meta,pred,refs[batch],pair,archive)
    return dict(truth_samples=truth_samples,archived={k:sim[k]['sha256'] for k in keys},source=proof['source'])


def main(backup,kit,out):
    p=lib.helper(kit)
    manifest=p.pinned(kit,Path('inputs.json'),KIT)
    sim,primary=p.indexes(backup)
    master=p.check_file(backup,primary['全场母源.npz'])
    with np.load(master,allow_pickle=False) as z:cases=extract(p,z)
    p.require(not out.exists() and not out.is_symlink() and out.parent.resolve()==out.parent,'output folder')
    with TemporaryDirectory(dir=out.parent) as temp:
        base=Path(temp)
        with ThreadPoolExecutor(max_workers=3) as pool:
            runs=[pool.submit(run,p,kit,manifest,base/str(i),case) for i,case in enumerate(cases)]
            controls=[pool.submit(run,p,kit,manifest,base/('minus'+str(j)),cases[0],missing)
                        for j,missing in enumerate(['package','.urdf','cutoff_audit.py'])]
            results=[f.result() for f in runs]
            negative=[f.result() for f in controls]
        checks=audit(p,backup,master,sim,manifest,results)
        summary={}
        for strict,label in [(False,'board'),(True,'host')]:
            rows=[m for m,_ in results if m['strict']==strict]
            for key in METHODS:
                score=[m[key] for m in rows]
                summary[label+'_'+key]=dict(matches=sum(all(x['identical'] for x in s['trace'].values()) for s in score),
                   mean_imu_mae=float(np.mean([s['imu_mae'] for s in score])),
                   mean_visual_mae=float(np.mean([s['vis_mae'] for s in score])),
                   wheel200=float(np.mean([s['errors'][0]['wheel_rmse'] for s in score])),
                   wz200=float(np.mean([s['errors'][0]['gyro_z'] for s in score])))
        print('summary',summary,flush=True)
        out.mkdir()
        for m,path in results:
            name='E%d_%s.npz'%(m['event'],'host' if m['strict'] else 'board')
            shutil.copyfile(path,out/name)
            p.require(p.sha(out/name)==m['output_sha256'],'saved result')
        p.write(out/'results.json',dict(version=p.VERSION,index=p.INDEX,primary=p.sha(master),
            supplement=KIT,runtime=p.check_runtime(),ruckig=p.sha(lib.LIB),
            gcc=subprocess_version(),negative=negative,checks=checks,cases=[m for m,_ in results],
            aggregate=summary,rollout_ms=1300,network=False,simulation_only=True))


def subprocess_version():
    import subprocess
    return subprocess.check_output(['/usr/bin/g++','-dumpfullversion'],text=True).strip()


if __name__=='__main__':main(*(Path(a).absolute() for a in sys.argv[1:]))
