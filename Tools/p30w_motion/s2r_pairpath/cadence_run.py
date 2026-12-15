"""Offline verification with two telemetry copies and immutable native rollout."""
import sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_camloop import encoder_run as previous
from s2r_crossdepth.phase_run import real,require,output,sha,roll
from .cadence_inputs import supplemental,root,compare,decoded,pad,prior,src,lat
from .cadence_score import assess,relative
from .cadence import MS,counter,extract

OLD=previous.OLD.parent.parent/'task_p30w_s2r_camloop/encoder'
PIN='517b6b6270b3c1707e12d639bdd465cebf8f71f439bc494c93740bb756a6505b'

def verify():
    previous.check()
    path=OLD/'SHA256SUMS'
    require(sha(path)==PIN,'parent')
    for line in path.read_text().splitlines():
        h,p=line.split('  ',1)
        require(sha(Path(p))==h,p)

def capture(name,r,on,off,manifest):
    session='D' if name.startswith('D') else 'C'
    inputs,mirror=compare(session,on,off+200*MS,manifest)
    arrays=decoded(inputs)
    info=dict(clip=name,start=on,end=off+200*MS)
    for k,clock,key in [('imu','raw_imu_send_ns','raw_imu'),('target','raw_target_send_ns','raw_target'),
                        ('state','send_ns','q'),('cmd','cmd_t','cmd')]:
        a,b=dict(inputs[k]),dict(mirror[k])
        require(len(a)==len(inputs[k]) and len(b)==len(mirror[k]),'duplicate')
        t,x=arrays[k]
        sel=(r[clock]>=on)&(r[clock]<off+200*MS)
        require(np.array_equal(r[clock][sel],t),name+' missing packet '+k)
        if k=='state':
            require(np.array_equal(x[:,:,0],r['q'][sel]) and np.array_equal(x[:,:,1],r['dq'][sel]),'joint archive')
        else:require(np.array_equal(x,r[key][sel]),name+' payload '+k)
        info[k+'_n']=len(a)
        info[k+'_max_ms']=np.diff(t).max()/MS
        info[k+'_pre_max_ms']=np.diff(r[clock][(r[clock]>=on-5000*MS)&(r[clock]<on)]).max()/MS
        if k!='cmd':
            common=a.keys()&b.keys()
            info[k+'_directed']=len(b)
            info[k+'_equal']=sum(a[i]==b[i] for i in common)
            require(len(a)==len(b)==info[k+'_equal'],name+' divergent copies '+k)
    mt,m=arrays['target']
    t,x=arrays['state']
    info.update(mit_jumps=lat.jumps(m),nonzero_errors=int((x[:,:,6]!=0).sum()),
                nonfinite=int((~np.isfinite(x)).sum()+(~np.isfinite(m)).sum()),
                axes=x.shape[1],imu_nano_start=int(arrays['imu'][0][0]),imu_nano_end=int(arrays['imu'][0][-1]))
    require(info['axes']==16 and info['nonfinite']==0,'coverage')
    if session=='D':
        p=r['pad_t']
        pick=(p>=on-100*MS)&(p<off+200*MS)
        info.update(pad_n=pick.sum(),pad_gap_ms=np.diff(p[pick]).max()/MS)
    else:info.update(pad_n=None,pad_gap_ms=None)
    stats=[]
    for j,axis in enumerate(r['joint_names']):
        stats.append(dict(clip=name,axis=axis,n=len(t),mit=len(mt),q_lo=x[:,j,0].min(),q_hi=x[:,j,0].max(),
                v_rms=real.rms(x[:,j,1]),torque_rms=real.rms(x[:,j,2]),cmd_q_rms=real.rms(m[:,j,0]),
                cmd_v_rms=real.rms(m[:,j,1]),error_n=int(np.sum(x[:,j,6]!=0))))
    return info,stats

def tail(r,on,off,manifest):
    file=root('C')/'自动补录/原地右转60度_001/独立复核_停稳窗.json'
    manifest[str(file.relative_to(src.BASE))]=sha(file)
    d=json.loads(file.read_text())
    ref=d['official_independent_tail']
    require(off==ref['zero_echo_board_ns'] and d['execution']=='aborted','separate trial')
    ti=r['raw_imu_send_ns']
    sl=slice(ti.searchsorted(ref['reference_board_ns']),ti.searchsorted(off+1200*MS))
    t,x=ti[sl],r['raw_imu'][sl]
    s=extract(t,x)
    y=relative(x[:,6:10])
    adj=relative(counter(t,x,s['slow']))
    require(t[0]==ref['reference_board_ns'] and s['good'].all(),'support')
    f=t[1:][s['slow']!=0]
    guard=d['online_reverse_guard']
    return dict(clip='C633',trial=d['trial'],status=d['execution'],phase=guard['stage'],
          official_settled=ref['measured_yaw_deg'],official_rebound=guard['rebound_deg'],
          command_ns=on,first_ms=(f[0]-on)/MS,last_ms=(f[-1]-on)/MS,before_zero_ms=(off-f[-1])/MS,
          after_zero=int((f>=off).sum()),post_offset_deg=adj[-1]-y[-1],
          post_variation_deg=np.ptp((adj-y)[t>=off]),peak_change_deg=max(abs(adj-y)))

def task(case):
    key,r,a,parts=prior.split(case)
    manifest={}
    if case is None:pad(manifest,r)
    rows={k:[] for k in ('仿真角速','原包','16轴','复演','闭环','姿态','时延','方向','低速复核')}
    z=grid=None
    if a is not None:
        z,seed,grid,receipt,_,_=prior.solve(key,r,a,0.)
        rows['复演'].append(receipt)
        if key!='C448':
            row,=[x for x in real.load_rows(OLD/'正式/复演.csv') if x['key']==key]
            require(all(row[k]==str(v) for k,v in receipt.items()),'parent state')
    names=a['names'] if a is not None else prior.base.hold.sim.archive('CL2')[2]['names']
    for clip,on,off in parts:
        stats,axes=capture(clip,r,on,off,manifest)
        clock,att,latency,direction,challenge=assess(clip,on,off,r,names,grid,z)
        if key=='C633':rows['低速复核'].append(tail(r,on,off,manifest))
        if key not in ('C448','C633'):
            original,=[x for x in real.load_rows(previous.OLD/'正式/自由.csv') if x['clip']==clip and float(x['arm'])==0]
            require(abs(float(original['yaw_rmse_deg'])-att[0]['yaw_rmse'])<1e-9 and
                    abs(float(original['tilt_rmse_deg'])-att[0]['tilt_rmse'])<1e-9,'score')
        rows['原包'].append(stats)
        rows['16轴']+=axes
        rows['仿真角速']+=challenge
        rows['闭环'].append(clock)
        rows['姿态']+=att
        rows['时延']+=latency
        rows['方向']+=direction
        print(clip,clock['flags'],clock['merge'],flush=True)
    return rows,manifest

def launch(dest):
    verify()
    manifest={}
    cases=supplemental(manifest)
    with ProcessPoolExecutor(3) as pool:
        chunks=list(pool.map(task,[None,*cases]))
    rows={k:sum([b[k] for b,m in chunks],[]) for k in chunks[0][0]}
    for _,m in chunks:manifest.update(m)
    require(len(rows['闭环'])==8 and len(rows['16轴'])==128,'coverage')
    require(sum(x['flags'] for x in rows['闭环'])==sum(int(x['flag'])!=0 for x in real.load_rows(dest/'异相.csv')),'event coverage')
    for name,res in rows.items():output(dest,name,res)
    (dest/'来源.json').write_text(json.dumps(dict(parent=PIN,sha=manifest),ensure_ascii=False,indent=2,sort_keys=True)+'\n')

if __name__=='__main__':launch(Path(sys.argv[1]))
