"""Prefix-only initial state plus the exact prerecorded MIT tape, no outcome labels inside MuJoCo."""
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import hashlib,json,sys,subprocess,shutil,tarfile
if __package__:
    from .vault import loader,KIT
else:
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from vault import loader,KIT

WINDOW=200_000_000
ANCHORS={'D2L':1797070574020016444,'D2R':1797070585660016444}
# A local process receives only initial measurements, issued commands and the original model.
CHILD="""
from pathlib import Path
import dynamics as d
import numpy as np
urdf,=Path('实验').rglob('*.urdf')
plant=d.load_model(urdf)
assert plant.sources['urdf_sha256']=='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
with np.load('controls.npz',allow_pickle=False) as inp:
 assert set(inp.files)=={'q','dq','imu','clock','tape','start','end','names','fields'}
 assert inp['names'].tolist()==list(d.JOINTS)
 assert inp['fields'].tolist()==list(d.TARGET_FIELDS[:6])
 initial={k:inp[k] for k in ('q','dq','imu')}
 assert [initial[k].shape for k in initial]==[(16,),(16,),(10,)]
 cmds=inp['tape']
 for mode,control in [('recorded',cmds),('held',np.broadcast_to(cmds[0],cmds.shape).copy())]:
  result=d.simulate(plant,int(inp['start']),int(inp['end']),initial,inp['clock'],control)
  with open('/run/result/'+mode+'.npz','xb') as f:
   np.savez_compressed(f,**result)
"""

def choose(d,anchor,window):
    times=d['send_ns']
    begin=int(np.searchsorted(times,anchor))
    for n in range(begin,min(len(times),begin+350)):
        t=times[n]
        if t+window>times[-1]:break
        stop=times.searchsorted(t+window,side='right')
        if not d['all_valid'][n:stop].all():continue
        if all(int(d[k+'_index'][n])==d['raw_'+k+'_send_ns'].searchsorted(t,side='right')-1
               for k in ('imu','target')):return n
    raise ValueError('no causal launch')


def prepare(p,d,anchor,base):
    n=choose(d,anchor,WINDOW)
    t=d['send_ns'][n];end=t+WINDOW
    it=d['raw_imu_send_ns'];jt=d['send_ns'];ct=d['raw_target_send_ns']
    checks={}
    for prefix,domain,limit in [('',jt,4),('raw_target_',ct,4),('raw_imu_',it,10)]:
        sl=slice(domain.searchsorted(t,side='right')-1,domain.searchsorted(end,side='right'))
        host=d[prefix+'mono_ns'][sl]
        age=int(t-domain[sl][0])
        gap=int(np.diff(domain[sl]).max())
        host_gap=int(np.diff(host).max())
        p.require(0<=age<=limit*10**6 and end-domain[sl][-1]<=limit*10**6 and
                  gap<=limit*10**6 and host_gap<=20_000_000,'discontinuity')
        checks[prefix or 'state']=dict(n=len(host),initial_age_ns=age,max_gap_ns=gap,max_host_gap_ns=host_gap)
    js=slice(n,jt.searchsorted(end,side='right'))
    p.require(not d['err_num'][js].any() and np.all(d['state_num'][js]==4096)
              and np.max(abs(np.diff(d['q'][js],axis=0)))<np.pi,'feedback status')
    cs=slice(ct.searchsorted(t,side='right')-1,ct.searchsorted(end,side='right'))
    tape=d['raw_target'][cs,:,:6]
    p.require(np.isfinite(tape).all() and (tape[:,:,3:]>=0).all(),'control')
    with (base/'controls.npz').open('xb') as f:
        np.savez_compressed(f,q=d['q'][n],dq=d['dq'][n],imu=d['imu'][n],clock=ct[cs],
            tape=tape,start=t,end=end,names=d['joint_names'],fields=d['target_fields'][:6])
    return dict(anchor=anchor,start=int(t),end=int(end),index=n,skipped=n-int(jt.searchsorted(anchor)),
                command=float(d['cmd'][n,2]),checks=checks,changed=int(np.any(np.diff(tape,axis=0),axis=(1,2)).sum()),
                input_sha256=p.sha(base/'controls.npz'))


def evaluate(p,d,result,meta):
    t,end=meta['start'],meta['end']
    select=lambda x:(x>t)&(x<=end)
    jt=d['send_ns'];it=d['raw_imu_send_ns'];j=select(jt);i=select(it)
    wheel=np.array([str(k).endswith('foot_joint') for k in d['joint_names']])
    y={}
    for mode in ('recorded','held'):
        with np.load(result/(mode+'.npz')) as z:
            a=z['t_ns']-t
            p.require(a[0]==0 and a[-1]==WINDOW and np.all(np.diff(a)>0),'clock')
            def error(actual,x,field):
                est=np.column_stack([np.interp(x-t,a,v) for v in z[field].T])
                return np.sqrt(np.mean((est-actual)**2,axis=0))
            q=error(d['q'][j],jt[j],'q')
            u=error(d['dq'][j],jt[j],'dq')
            w=error(d['raw_imu'][i,3:6],it[i],'gyro')
            y[mode]=dict(output_sha256=p.sha(result/(mode+'.npz')),joint_position_rmse=q.tolist(),
                 joint_velocity_rmse=u.tolist(),gyro_rmse=w.tolist(),leg_rad=float(np.mean(q[~wheel]**2)**.5),
                 wheel_rad_s=float(np.mean(u[wheel]**2)**.5),wz_rad_s=float(w[2]))
    p.require(y['recorded']['output_sha256']!=y['held']['output_sha256'] and
              y['recorded']['wheel_rad_s']!=y['held']['wheel_rad_s'],'insensitive intervention')
    return dict(**meta,measurements=dict(imu=int(i.sum()),state=int(j.sum())),runs=y)


def run(backup,kit,out):
    p=loader(kit)
    sim,primary=p.indexes(backup)
    master=p.check_file(backup,primary['全场母源.npz'])
    with np.load(master,allow_pickle=False) as z:d=dict(z)
    manifest=p.pinned(kit,Path('inputs.json'),KIT)
    chosen=[r for r in manifest['rows'] if r['path'].endswith(('/replay.py','/dynamics.py','/dynamics_score.py',
                        '/p30w_c0_hw0d3.urdf','/p30w_c0_hw0d3.xml','/scene.xml','/joint_info.yaml'))]
    p.require(len(chosen)==7,'scope')
    res={}
    with TemporaryDirectory() as root:
        parent=Path(root)
        p.supplement(kit,manifest,parent/'all')
        for tag,anchor in ANCHORS.items():
            base=parent/tag;output=parent/(tag+'-generated')
            output.mkdir()
            for r in chosen:
                rel=p.relative(r['path'])
                (base/rel).parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(parent/'all'/rel,base/rel)
            meta=prepare(p,d,anchor,base)
            p.verify_tree(base,chosen+[p.record(base/'controls.npz','controls.npz')])
            cmd=p.sandbox(base,output)[:-3]+['-c',CHILD]
            job=subprocess.run(cmd,timeout=60,capture_output=True,env={'PATH':'/usr/bin:/bin'})
            p.require(job.returncode==0,job.stderr.decode()[-800:])
            res[tag]=evaluate(p,d,output,meta)
            print(tag,{k:[v['leg_rad'],v['wheel_rad_s'],v['wz_rad_s']] for k,v in res[tag]['runs'].items()})
    p.write(out,dict(axes=d['joint_names'].tolist(),windows=res,master_sha256=p.sha(master),
                     restored=chosen,scope='historical MIT replay, nominal factory model, isolated process'))


if __name__=='__main__':run(*(Path(a).absolute() for a in sys.argv[1:]))
