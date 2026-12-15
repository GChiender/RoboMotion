"""Independent replay and virtual geometry verification, including rejected arrivals."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys, math
import numpy as np
from s2r_async.ground_score import yaw
from s2r_corridor import score,yaw as slow
from s2r_drift.yaw_audit import still
from s2r_dispatch.collate import csv_out
from .arrival_run import g,load,sha,write,paths,require,DEV,REG,arrival
from .arrival_test import residual,arrival_side


def verify_request(path,row,f,original,mode,record):
    """Bound control history to the pose seen by dispatch, not simulated truth."""
    site=row['site']
    if mode=='旧档':return None,None,None
    log=path/(site+'.npz')
    require(sha(log)==record['control'],'control file')
    with np.load(log) as z:l=z['log']
    with np.load(f/'trace.npz') as z,np.load(original/'trace.npz') as base:
        ob=z['observations'];u=z['requested']
        require(len(l)==len(ob) and np.array_equal(l[:,0],ob[:,0]) and np.array_equal(l[:,2:5],ob[:,2:5]),'pose')
        require(np.array_equal(l[:,11],l[:,14]) and np.all(l[:,13]<=l[:,10]),'unapproved translation')
        if mode!='末段限速':require(np.array_equal(l[:,10],l[:,13]),'speed')
        changed=np.flatnonzero(np.any(l[:,10:13]!=l[:,13:16],axis=1))
        require(np.array_equal(l[changed,13:16],u[changed]) and np.all(ob[changed,17]==1),'unauthorized yaw')
        route=load(f/'review.json')['tasks']
        for i in range(len(l)):
            _,goal,h,inspect=route[int(ob[i,1])]
            require([*goal,h]==list(l[i,5:8]),'goals')
            permit=l[i,1]!=0.
            if permit:require(not inspect and ob[i,17]==1,'permit')
            x,y,theta=ob[i,2:5]
            a=(goal[0]-x)*math.cos(h)+(goal[1]-y)*math.sin(h)
            err=g.sim.gc.wrap(h-theta)
            require(l[i,8]==a and l[i,9]==err,'heading and distance')
            cmd=l[i,10:13]
            if mode!='原方案':cmd=arrival.correct(cmd,a,err,permit)
            if mode=='末段限速':cmd=slow.taper(cmd,a,permit)
            if mode=='侧差修正':cmd=arrival_side.bend(cmd,a,residual(x,y,*goal,h),permit)
            require(list(cmd)==list(l[i,13:16]),'command replay')
        first=int(changed[0]) if len(changed) else len(l)
        require(np.array_equal(z['warm'],base['warm']),'warmup')
        for field in ('plant','observations','command','requested','mit','torques'):
            require(np.array_equal(z[field][:first],base[field][:first]),field+' prefix')
        if len(changed):
            require(np.array_equal(z['observations'][first],base['observations'][first]) and
                not np.array_equal(u[first],base['requested'][first]),'first intervention')
        else:require(sha(f/'trace.npz')==sha(original/'trace.npz'),'original reproduction')
    return len(changed),first*20 if len(changed) else None,abs(l[:,12]-l[:,15]).max()


def trace(path,f,mode,row):
    log=load(f/'review.json')
    with np.load(f/'trace.npz') as z,np.load(path/'hold.npz') as m:
        pose=np.vstack([z['warm'][-1],z['plant'][:,:13]])
        ob=z['observations'];u=z['requested'];cmd=z['command']
        v=m['peak_xy'][160:];w=m['peak_spin'][160:]
    stop=np.r_[False,still(pose[:-1],v,w)]
    bad=(v>.01)|(w>.05)
    records=[]
    for item in log['geometry']:
        t=item['ms'];e=next(e for e in log['events'] if e['ms']==t)
        if 'RESUME' in e['effects']:continue
        k=t//20
        idx=e['requested']
        station,xy,h,inspect=log['tasks'][idx]
        z=item['result']
        accepted=int(e['status'] in ('COMPLETED','STEP_DONE'))
        require(bool(accepted)==bool(z['allow']) and z['age_ms']==100,'geometry confirmation')
        angular=5.-z['error_deg']-z['yaw_pad_deg']
        distance=1000*(.08-z['error_m']-z['position_pad_m'])
        require((angular>=0 and distance>=0)==bool(accepted),'limits')
        j=int(np.flatnonzero(np.any(abs(cmd[:k])>1e-10,axis=1))[-1])+1
        i=int(np.flatnonzero(np.any(abs(u[:k])>1e-10,axis=1))[-1])+1
        require(i<=j<k,'clock order')
        # An inspection starts at rest and shares the last navigation zero.
        stationary=np.flatnonzero(stop[j+25:k+1])+j+25
        first=int(stationary[0]) if len(stationary) else None
        late=np.flatnonzero(bad[first:k])+first if first is not None else []
        err=lambda theta:math.degrees(g.sim.gc.wrap(h-theta))
        records.append(dict(site=row['site'],mode=mode,step=idx+1,station=station+1,inspect=int(inspect),
            accepted=accepted,reason=z['reason'],request_zero_ms=i*20,command_zero_ms=j*20,
            reading_ms=t-100,decision_ms=t,request_error_deg=err(ob[i,4]),command_error_deg=err(ob[j,4]),
            after_zero_deg=err(yaw(pose[k]))-err(yaw(pose[j])),physical_error_deg=err(yaw(pose[k])),
            prior_yaw_deg=err(item['prior'][-1]),estimate_deg=z['error_deg'],yaw_pad_deg=z['yaw_pad_deg'],
            margin_deg=angular,estimate_mm=z['error_m']*1000,pad_mm=z['position_pad_m']*1000,margin_mm=distance,
            first_still_ms=first*20 if first is not None else None,late_ticks=len(late),
            late_peak_mm_s=np.max(v[late])*1000 if len(late) else None))
    require(len(records)==row['steps']+(row['reason']=='geometry_outside_arrival'),'arrivals')
    return records


def run(job):
    root,ref,cam,maps,period,site,mode,rec=job
    folder=root/mode if mode!='旧档' else ref
    original=load(ref/'45'/(site+'_sr9.json'))
    data=load(folder/'45'/(site+'_sr9.json'))
    if rec is not None:require(rec['record']==data,'ticket')
    if mode=='原方案':require(data==original,'baseline reproducibility')
    row,acks,resumes,photos=score.single((folder,maps,cam,45,data['entry'],period))
    require(row['site']==site and row['model']=='sr9' and row['surface']=='DW','site')
    path,f=score.folder(folder,row)
    p,base=score.folder(ref,row)
    n,first,peak=verify_request(folder,row,f,base,mode,rec)
    records=trace(path,f,mode,row)
    row.update(mode=mode,changes=n,first_change_ms=first,max_yaw_change_rad_s=peak,
            min_deg=min((v['margin_deg'] for v in records),default=None),
            min_mm=min((v['margin_mm'] for v in records),default=None),
            rebound_stops=len({v['command_zero_ms'] for v in records if v['late_ticks']}))
    for v in acks+resumes+photos:v['mode']=mode
    return [row],acks,resumes,photos,records


def main(o,root,dest,scope):
    data,src,cam,prior,ref=paths(o)
    g.d.offline()
    maps=load(src/'全部地图.json')
    d=load(root/'冻结.json');e=load(root/'补充冻结.json')
    require(sha(ref/'冻结.json')==d['reference'] and sha(ref/'运行.json')==d['previous'] and
            sha(root/'运行.json')==e['previous'] and sha(root/'冻结.json')==e['base'] and
            sha(src/'全部地图.json')==d['geometry'],'sources')
    for k,v in {**d['sources'],**e['sources']}.items():require(sha(g.ROOT/k)==v,k)
    jobs=[]
    if scope=='main':
        jobs=[(s,'旧档',None) for s in DEV+REG]
        tasks=[('运行.json',d),('补充运行.json',e)]
    elif scope=='slow':
        state=load(root/'限速冻结.json')
        require(sha(root/'冻结.json')==state['base'] and sha(root/'运行.json')==state['previous'],'speed inputs')
        for k,v in state['sources'].items():require(sha(g.ROOT/k)==v,k)
        tasks=[('限速运行.json',state)]
    else:raise ValueError('scope')
    for name,design in tasks:
        for key,r in zip(design['jobs'],load(root/name),strict=True):
            require(key==[r['site'],r['mode']],'job')
            jobs.append((*key,r))
    require(len(jobs)==(39 if scope=='main' else 6),'matrix')
    with ProcessPoolExecutor(2) as pool:
        results=list(pool.map(run,[(root,ref,cam,maps,d['noise_ticks'],*j) for j in jobs]))
    dest.mkdir()
    for k,label in enumerate(['任务','回执','恢复','点检','到位']):
        table=[item for group in results for item in group[k]]
        csv_out(dest/(label+'.csv'),table)
        print(label,len(table))
    write(dest/'审核.json',dict(code=sha(Path(__file__)),source=sha(root/tasks[-1][0]),
              reports={p.name:sha(p) for p in sorted(dest.glob('*.csv'))}))


if __name__=='__main__':main(*map(Path,sys.argv[1:4]),sys.argv[4])
