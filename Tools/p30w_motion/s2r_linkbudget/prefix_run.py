"""Calibrate uniform causal sampling clocks on five C clips, before the D12 audit."""
from pathlib import Path
import csv,json,sys
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from s2r_support.plant import source,base,sim,HERE,AXES,real,sha,save
from s2r_support.phase import Feed,prior
from s2r_contact.policy_closed import cycle
from s2r_contact import policy_clock as clock
from .prefix import check,take,nominal_delta,MS,FIT,PANEL,BASE,select

HERE2=HERE.parents[1]/'task_p30w_s2r_linkbudget/prefix'
PIN='f66334c9e4e2bc8406cfa93620188ce1fa7e18a532307b762eb718f65e75b795'
def pins():
    old=HERE.parent/'SHA256SUMS'
    check(sha(old)==PIN,'parent')
    sources={line.split('  ',1)[1]:line.split('  ',1)[0] for line in old.read_text().splitlines()}
    for name in ('条件','更新'):
        f=HERE/('整段/'+name+'.csv')
        check(sha(f)==sources[str(f.relative_to(real.ROOT))],'changed clock')
    return {p.name:sha(p) for p in [old,Path(__file__),Path(__file__).with_name('prefix.py'),
        HERE2/'plan.md',Path(clock.__file__),clock.LIB,clock.BRIDGE,Path(prior.__file__),Path(sim.prior.past.__file__)]}

def load(key):
    r,a=source(key)
    p=base.order(r['joint_names'],AXES)
    data=[x for x in real.load_rows(HERE/'整段/更新.csv') if x['clip']==key and x['imu_us']=='1000']
    ref,=[x for x in real.load_rows(HERE/'整段/条件.csv') if x['clip']==key and x['imu_us']=='1000']
    def get(k):return np.array([int(x[k]) for x in data])
    seed=sim.prior.inputs('D1' if key=='D12' else key,r,a)
    t=get('tick')
    grid=t[0]+np.arange(-300,2*len(a['t']))*10*MS
    slots=np.searchsorted(grid,t)
    np.testing.assert_array_equal(grid[slots],t)
    mt=r['raw_target_send_ns']
    idx=mt.searchsorted(t[0]-MS)+np.arange(-300,2*len(a['t']))*5
    check(idx[0]>=5 and idx[-1]<len(mt) and get('strict').all(),'invalid window')
    bound=slice(idx[290]-10,idx[-1]+1)
    stamps=mt[bound]
    h=r['raw_target'][bound,:,6]
    check(np.all(h==h[:,:1]) and np.all(np.diff(h[:,0])%200==1) and
          np.diff(stamps).min()>0 and np.diff(stamps).max()<=4*MS and
          np.max(abs(mt[idx[290:]]-grid[290:]))<1_500_000,'MIT sequence')
    # Only tracking reads MIT before the seed actor's history.
    broad=slice(idx[0]-5,idx[-1]+1)
    full=r['raw_target'][broad,:,6]
    gaps=np.diff(mt[broad])
    valid_clock=bool(np.all(full==full[:,:1]) and np.all(np.diff(full[:,0])%200==1)
                     and 0<gaps.min() and gaps.max()<=4*MS and np.max(abs(mt[idx]-grid))<1_500_000)
    np.testing.assert_array_equal(mt[idx[slots]],get('paired'))
    np.testing.assert_array_equal(mt[idx[slots]-1],get('previous'))
    pre=np.arange(290,300,2)
    np.testing.assert_array_equal(mt[idx[pre]],seed['fire'])
    packet=r['raw_target'][idx[slots]-1][:,p,:6]
    actual=r['raw_target'][idx[slots]][:,p,:6]
    cmd,times=r['cmd'],r['cmd_t']
    jt,it=r['send_ns'],r['raw_imu_send_ns']
    fences=np.minimum(mt[idx],grid)
    check((mt[idx[slots]-1]<fences[slots]).all() and (mt[idx[pre]-1]<fences[pre]).all(),'MIT leak')
    srefs=np.r_[pre,slots]
    result=[];info={};memo={}
    for model,lag in PANEL:
        if model=='tracking' and not valid_clock:
            result.append(dict(clip=key,model=model,lag_us=lag,n=len(t),ok=0,same_slots=None,
                commands_early=None,sensors_early=None,hits=0,restored=None,lost=None,first_31=None,targets='',
                prefix_q_changed=None,prefix_imu_changed=None,changed_q=None,changed_imu=None,command_key=''))
            continue
        query=grid+nominal_delta(grid,mt[idx-5],model) if model=='tracking' else grid
        ids=take(times,query,lag,52*MS)
        req=cmd[ids]
        shaped=clock.smooth(req,True)
        walk,fire=cycle(shaped[300:])
        ok=np.array_equal(grid[300:][fire],t) and np.array_equal(walk[fire],get('walk'))
        in_time=bool((times[ids]<fences).all())
        check(np.isfinite(shaped).all(),'SE2')
        j=take(jt,query[srefs],1450,7*MS)
        i=take(it,query[srefs],1000,16*MS)
        if model=='old':
            j[:5]=np.searchsorted(jt,seed['joint'])
            i[:5]=np.searchsorted(it,seed['imu'])
            np.testing.assert_array_equal(seed['shaped'],shaped[pre])
            np.testing.assert_array_equal(jt[j[5:]],get('joint'))
            np.testing.assert_array_equal(it[i[5:]],get('imu'))
        prior_ok=bool((np.maximum(jt[j],it[i])<fences[srefs]).all())
        check(not np.any(cycle(shaped[289:300])[0]),'changed prehistory mode')
        row=dict(clip=key,model=model,lag_us=lag,n=len(t),ok=int(ok and prior_ok and in_time),same_slots=int(ok),
                 commands_early=int(in_time),sensors_early=int(prior_ok),hits=0,restored=0,lost=0,first_31=0,
                 targets='',prefix_q_changed=int(np.sum(seed['joint']!=jt[j[:5]])),
                 prefix_imu_changed=int(np.sum(seed['imu']!=it[i[:5]])),
                 changed_q=int(np.sum(get('joint')!=jt[j[5:]])),changed_imu=int(np.sum(get('imu')!=it[i[5:]])),
                 command_key=real.fingerprint(req))
        if not row['ok']:
            result.append(row)
            continue
        fp=real.fingerprint(shaped[srefs],j,i)
        if fp not in memo:
            local=dict(seed,shaped=shaped[pre],q=r['q'][j[:5]][:,p],dq=r['dq'][j[:5]][:,p],
                       omega=r['raw_imu'][i[:5],3:6],down=sim.prior.past._gravity(r['raw_imu'][i[:5]]))
            actor=prior.Driver('zero').stand
            sim.prior.past._replay(actor,local)
            if model=='old':np.testing.assert_array_equal(actor._history,seed['history'])
            driver=prior.Driver('zero')
            driver.walk.reset();driver.stand.reset();driver.mode=False
            driver.stand._previous=local['action'].copy()
            driver.stand._history=actor._history.copy()
            f=Feed(driver,'limited',local['anchor'].copy())
            obs=r['raw_imu'][i[5:]]
            down=sim.prior.past._gravity(obs)
            pred=np.array([f.action(int(walk[u-300]),obs[k,3:6],down[k],r['q'][j[k+5],p],
                        r['dq'][j[k+5],p],shaped[u],packet[k]) for k,u in enumerate(slots)])
            diff=abs(pred-actual)
            hit=(diff<=[1e-6,1e-5,1e-8,1e-8,1e-8,1e-8]).all(axis=(1,2))
            check(np.isfinite(diff).all(),'numeric')
            memo[fp]=(hit,real.fingerprint(pred))
        hit,digest=memo[fp]
        if (model,lag)==BASE:
            np.testing.assert_array_equal(hit,get('hit'))
            check(digest==ref['targets'],'original hash')
        old=get('hit').astype(bool)
        row.update(hits=int(hit.sum()),first_31=int(hit[:31].sum()),targets=digest,
                   restored=int((hit & ~old).sum()),lost=int((~hit & old).sum()))
        result.append(row)
        info[(model,lag)]=dict(t=t,joint=jt[j[5:]],imu=it[i[5:]],cmd=times[ids[slots]],hit=hit.astype(int),
                             paired=get('paired'),previous=get('previous'))
    check(BASE in info,'invalid base')
    for row in result:
        row.update(mit_eligible=int(valid_clock or row['model']!='tracking'),
                   longest_context_gap_ns=int(gaps.max()),context_gap_slot=int(np.argmax(gaps))-5,
                   longest_used_mit_gap_ns=int(gaps.max() if row['model']=='tracking' else np.diff(stamps).max()))
    return result,info

def run(key):
    with TemporaryDirectory() as tmp,patch.object(clock,'WORK',Path(tmp)),patch.object(sim.prior.past,'HERE',Path(tmp)):
        rows,info=load(key)
        print(key,[(k['model'],k['lag_us'],k['hits']) for k in rows if k['lag_us']==1450],
              'valid',len(info),'unique',len(set(r['targets'] for r in rows if r['ok'])),flush=True)
        return rows,info

def details(infos,chosen):
    for k,info in infos.items():
        origin=info[BASE];trial=info.get(chosen)
        for u,t in enumerate(origin['t']):
            def values(x):return [int(x[k][u]) for k in ('hit','joint','imu','cmd')] if x else [None]*4
            yield dict(clip=k,update=u,tick=int(t),paired=int(origin['paired'][u]),previous=int(origin['previous'][u]),
                       **dict(zip(('hit','joint','imu','cmd','new_hit','new_joint','new_imu','new_cmd'),
                                  values(origin)+values(trial))))

def fit(dest):
    lock=pins()
    with ProcessPoolExecutor(3) as pool:
        packs=list(pool.map(run,FIT))
    rows=[x for records,_ in packs for x in records]
    tied=select(rows)
    cross=[]
    for omitted in FIT:
        choice=select([r for r in rows if r['clip']!=omitted],tuple(k for k in FIT if k!=omitted))[0]
        trial,=[r for r in rows if r['clip']==omitted and (r['model'],r['lag_us'])==choice]
        base,=[r for r in rows if r['clip']==omitted and r['model']=='old']
        cross.append(dict(**trial,baseline=base['hits']))
    first=HERE2/'首轮/标定'
    before=json.loads((first/'冻结.json').read_text())
    check(tied==list(map(tuple,before['clocks'])) and all(sha(first/k)==v for k,v in before['sources'].items()),'changed choice')
    dest.mkdir()
    save(dest,'标定',rows);save(dest,'留一',cross)
    save(dest,'标定逐拍',list(details(dict(zip(FIT,[s for _,s in packs])),tied[0])))
    for name in ('标定','留一','标定逐拍'):
        prior_rows=real.load_rows(first/(name+'.csv'))
        fresh=real.load_rows(dest/(name+'.csv'))
        check(len(prior_rows)==len(fresh) and all(all(a==rr[k] for k,a in r.items()) for r,rr in zip(prior_rows,fresh)),'changed calibration')
    result=dict(pins=lock,clocks=tied,selected=tied[0],sources={f.name:sha(f) for f in sorted(dest.glob('*.csv'))})
    check(lock==pins(),'code changed')
    with (dest/'冻结.json').open('x') as f:print(json.dumps(result,indent=2,ensure_ascii=False),file=f)
    print(tied,flush=True)

def verify(dest):
    freeze=json.loads((dest/'冻结.json').read_text())
    check(freeze['pins']==pins() and all(sha(dest/k)==v for k,v in freeze['sources'].items()),'invalid freeze')
    choice=tuple(freeze['selected'])
    tied=list(map(tuple,freeze['clocks']))
    rows,info=run('D12')
    for r in rows:r.update(equivalent=int((r['model'],r['lag_us']) in tied),selected=int((r['model'],r['lag_us'])==choice))
    save(dest,'复验',rows);save(dest,'复验逐拍',list(details({'D12':info},choice)))
    same=[info[k]['hit'] for k in tied if k in info]
    eligible=[r for r in rows if r['equivalent'] and r['ok']]
    result=dict(ties=len(tied),valid_ties=len(eligible),changed_consensus=int(np.ptp(np.stack(same),axis=0).sum()) if same else None,
                fewest=min((r['hits'] for r in eligible),default=None),most=max((r['hits'] for r in eligible),default=None),
                selected=next(r for r in rows if r['selected']),base=rows[0],freeze=sha(dest/'冻结.json'))
    with (dest/'复验.json').open('x') as f:print(json.dumps(result,indent=2,ensure_ascii=False),file=f)
    print(result)
if __name__=='__main__':
    mode,folder=sys.argv[1:]
    if mode=='fit':fit(Path(folder))
    elif mode=='verify':verify(Path(folder))
    else:raise ValueError('mode')
