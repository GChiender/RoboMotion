"""History only. Reuse the locally frozen SR9 model and strict P30W board-clock reader."""
from pathlib import Path
import hashlib,json,csv,sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r.native import World
from policy_live import dyn,SOURCE
from replay_group import _load
from experiment import boundaries,edge_results,enrich,phase_metrics,compare,check_imu,check_heart,audit
from geometry import bundle
from s2r_rgb.inputs import write,sha,require,MS

TAGS=('factory','delay','sr8','ref_j')
CASE=('A0','B6','C79','C184','D27')
STATUS=['position','velocity','effort','motor_temp','pcb_temp','state_num','err_num','heart']


def envelope(labels,state,joints,target_labels,imu_labels):
    require(list(labels)==STATUS and list(joints)==list(dyn.JOINTS) and list(target_labels)==list(dyn.TARGET_FIELDS)
            and list(imu_labels)==list(dyn.IMU_FIELDS) and state.ndim==3 and state.shape[1:]==(16,8),'bad layout')
    return {key:state[:,:,k] for k,key in enumerate(('q','dq','tau',*STATUS[3:]))}


def effective(grid,stamps,lag):
    require((np.diff(stamps)>0).all() and (np.diff(grid)>0).all() and (lag>=0).all(),'order')
    idx=stamps.searchsorted(grid[:,None]-lag,'right')-1
    require((idx>=0).all(),'missing history')
    return idx


def gate(row):
    a,b,c=map(lambda x:np.asarray(row[x]),('leg_rad','wheel_rad_s','gyro_rad_s'))
    d,e=row['gravity_rmse_deg'],row['gravity_max_deg']
    allv=np.r_[a,b,c,d,e]
    require(a.shape==(12,) and b.shape==(4,) and c.shape==(3,) and
        np.isfinite(allv).all() and min(allv)>=0,'invalid metrics')
    n=int(sum(a<=.02)+sum(b<=.15))
    return n,bool(n==16 and d<=1. and e<=3. and c.max()<=.05)


def read_case(base,name):
    spec=json.loads((base/'sessions.json').read_text())
    meta=spec['cases'][name]
    path=base/(name+'.npz')
    require(meta['sha256']==sha(path) and meta['replay']['ok'],'source or continuity')
    with np.load(path) as f:p=dict(f)
    w=envelope(p['state_fields'],p['state'],p['joint_names'],p['target_fields'],p['imu_fields'])
    for k in ('joint_names','target_fields','imu_fields'):w[k]=p[k]
    for k in ('target','imu','state'):
        prefix='' if k=='state' else 'raw_'+k+'_'
        w[prefix+'send_ns']=p[k+'_board_ns']
        w[prefix+'mono_ns']=p[k+'_host_mono_ns']
        if k!='state':w['raw_'+k]=p[k]
    start,end=map(int,(p['start_ns'],p['end_ns']))
    t=w['raw_target_send_ns']
    require(start==meta['start_ns'] and end==meta['end_ns'] and start<end,'anchors')
    if name=='A0':
        rise,hold,sit,release=boundaries(t,p['target'],start)
        require(release==end,'release')
        phases=[('rise',start,hold),('hold',hold,sit),('sit',sit,end)]
    else:phases=[('sit',start,end)]
    return w,[*phases,('release',end,end+300*MS)],spec['urdf_sha256']


def prepare(w,spans):
    a=spans[0][1]
    end=spans[-1][2]-1
    # Use original host monotonic receive stamps, never infer tie order.
    ts=w['send_ns']
    for i in np.argsort(abs(ts-(a-40*MS))):
        t=int(ts[i])
        if not a-100*MS<=t<a:continue
        if all((k:=w[p+'send_ns'].searchsorted(t,'right')-1)>=0 and
               w[p+'mono_ns'][k]<w['mono_ns'][i] for p in ('raw_target_','raw_imu_')):break
    else:raise ValueError('missing causal initial state')
    proof=audit(w,t,end)
    require(not proof['issues'],'missing data or status')
    ww=dict(w,t0_ns=t,t1_ns=end)
    obs=dyn.inputs(ww)
    hist=dyn.inputs(ww,history_ns=4*MS)
    check_heart(w['raw_target'][hist[7]:hist[7]+len(hist[3]),:,6])
    check_imu(obs[5]['tu'],obs[5]['imu'])
    proof.update(init_ns=t,stop_ns=end,ages_ns=obs[6],
        command_sha256=hashlib.sha256(hist[3].tobytes()+hist[4].tobytes()).hexdigest())
    return obs,hist,proof


def score_one(w,spans,obs,hist,sim):
    start=spans[0][1]
    _,v=compare(dict(kind='stand'),start,obs[5],sim)
    enrich(v,start,obs[5],sim)
    values={};edges={}
    for part,a,b in spans:
        r=phase_metrics(v,a-start,b-start)
        r.update(start_ns=a,stop_ns=b)
        mask=(v['imu_ns']>=a-start)&(v['imu_ns']<b-start)
        r['gravity_max_deg']=float(max(v['gravity_error_deg'][mask]))
        r['tilt_peak_error_ns']+=start
        r['passed_axes'],r['passed']=gate(r)
        values[part]=r
        edge=edge_results(w,obs,sim,a,b)['joints']
        require(len(edge)==16 and len({x['joint'] for x in edge})==16,'edges')
        edges[part]=edge
    v['anchor_ns']=np.int64(start)
    return values,edges,v


def job(args):
    base,out,name,tag=args
    w,spans,urdf=read_case(base,name)
    card,bots=_load(SOURCE)
    require(urdf==card['urdf_sha256'],'wrong robot')
    obs,hist,proof=prepare(w,spans)
    if tag in ('sr8','ref_j'):bot=bots[tag]
    else:bot=dyn.load_model(bundle(SOURCE)[2]['urdf'])
    params=None if tag=='factory' else card['effective_parameters']
    sim=dyn.simulate(bot,*hist[:5],parameters=params)
    t=sim['t_ns']
    lag=dyn.parameter_arrays(params)[0]
    check=effective(t,hist[3],lag)
    if 'effective_command_index' in sim:np.testing.assert_array_equal(check,sim['effective_command_index'])
    else:np.testing.assert_array_equal(check,np.repeat(sim['command_index'][:,None],16,axis=1))
    require(t[0]==hist[0] and t[-1]==hist[1] and np.diff(t).max()<=500000,'clock')
    scores,edges,v=score_one(w,spans,obs,hist,sim)
    key=f'{name}_{tag}'
    with (out/(key+'.npz')).open('xb') as f:
        np.savez_compressed(f,**v,sim_board_ns=t,cmd_board_ns=hist[3],command=hist[4],lag_ns=lag)
    row=dict(segment=name,model=tag,model_sha256=dyn.model_fingerprint(bot),
        proof=proof,scores=scores,edges=edges,trace=key+'.npz')
    write(out/(key+'.json'),row)
    return row


def tables(out,rows):
    data=[];delay=[]
    for z in rows:
        name,model=z['segment'],z['model']
        for phase,r in z['scores'].items():
            for i,joint in enumerate(dyn.JOINTS):
                wheel=i%4==3
                idx=i//4 if wheel else (i//4)*3+i%4
                value=r['wheel_rad_s' if wheel else 'leg_rad'][idx]
                lim=.15 if wheel else .02
                data.append(dict(segment=name,model=model,phase=phase,joint=joint,unit='rad/s' if wheel else 'rad',
                                 rmse=value,limit=lim,passed=value<=lim))
            for e in z['edges'][phase]:
                row=dict(segment=name,model=model,phase=phase,joint=e['joint'],command_ns=e['command_ns'])
                for label in ('real','sim'):
                    row[label+'_status']=e[label]['status']
                    row[label+'_ms']=e[label].get('delay_ms')
                for k in ('real_minus_sim_ms','bracket_ms','sample_within_4ms','interval_within_4ms'):
                    row[k]=(e['pair'] or {}).get(k)
                delay.append(row)
    for filename,values in [('分段逐轴.csv',data),('边沿时延.csv',delay)]:
        with (out/filename).open('x',newline='',encoding='utf-8-sig') as f:
            writer=csv.DictWriter(f,fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)


def run(base,out):
    out.mkdir()
    card,bots=_load(SOURCE)
    write(out/'plan.json',dict(card=card,script=sha(Path(__file__)),dynamics=sha(Path(dyn.__file__)),
         source=sha(base/'sessions.json'),cases=CASE,models=TAGS,board_margin_ms=[40,300],
         training_overlap=['A0'],fit=False))
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows=list(pool.map(job,[(base,out,n,m) for n in CASE for m in TAGS]))
    for name in CASE:
        require(len({r['proof']['command_sha256'] for r in rows if r['segment']==name})==1,'changed commands')
    tables(out,rows)
    write(out/'summary.json',[{k:v for k,v in r.items() if k!='edges'} for r in rows])
    for r in rows:
        print(r['segment'],r['model'],[(k,x['passed_axes'],round(max(x['leg_rad']),4),round(max(x['wheel_rad_s']),4),
            round(x['gravity_rmse_deg'],3),round(max(x['gyro_rad_s']),3)) for k,x in r['scores'].items()])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
