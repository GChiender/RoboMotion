"""SR12 sampling phase sensitivity on the four SR11 turns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import sys
from unittest.mock import patch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'policy'))
import numpy as np
import turn_cases as tc
from turn_cases import require,MS
import turn_summary as ts
import prior_phase

original_driver=tc.Driver


def packet_rows(t,ticks,order,target_order,lag):
    require(lag in (0,1) and np.all(np.diff(t)>0),'unknown lag or unordered state')
    j=t.searchsorted(ticks)-1-lag
    require(np.all(j>=0) and np.all(ticks-t[j]<=6*MS) and np.all(order[j]<target_order),
            'missing, stale or unordered packet')
    return j


def prepare(c,w,lag):
    """Only pre-t0 rows may supply q/dq. All other rows supply timestamps alone."""
    clean=ts.scrub(c)
    t0,warm=c['t0'],c['warm']
    t=w['send_ns']
    j=packet_rows(t,c['ticks'],w['state_order'],w['raw_target_order'][c['ids']],lag)
    stamps=t[j]
    require(np.all(stamps[:warm]<t0) and np.all(stamps[warm+1:]>=t0),'unexpected prehistory')
    clean['state_time']=stamps.copy()
    prior=None
    if stamps[warm]<t0:
        require(lag==1 and j[warm]+1<len(t) and t[j[warm]+1]==t0,'not the pre-t0 packet')
        prior=tuple(w[key][j[warm],c['order']].copy() for key in ('q','dq'))
        # The solver starts at t0. Its placeholder q/dq pair is replaced once by Prime.
        clean['state_time'][warm]=t0
    for key in ('q','dq'):
        clean[key][:warm]=w[key][j[:warm]][:,c['order']]
    return clean,stamps,prior


class Prime:
    def __init__(self,driver,warm,prior):
        self.driver,self.warm,self.prior=driver,warm,prior
        self.steps=0

    def step(self,walking,omega,gravity,q,dq,yaw,previous=None):
        if self.steps==self.warm and self.prior is not None:
            q,dq=self.prior
        self.steps+=1
        return self.driver.step(walking,omega,gravity,q,dq,yaw,previous)


def rollout(c,w,lag,card,bot,end):
    clean,_,prior=prepare(c,w,lag)
    if prior is None:
        return tc.rolling(clean,card,bot,end)
    # Only this worker uses the wrapper. No shared engine is written or edited.
    d=Prime(original_driver(),c['warm'],prior)
    with patch.object(tc,'Driver',return_value=d):
        result=tc.rolling(clean,card,bot,end)
    require(d.steps==c['warm']+len(result[0]),'unexpected number of driver calls')
    return result

ROOT=tc.OUT/'闭环复算'
SELECTION=tc.OUT/'静立选择/selection.json'
DEST=tc.SOURCE/'转向接触与制动复验/采样相位'
SELECTION_SHA='c4d20b42dd89c407efe0b23fd2146741622ea09c3cf7855ced22738264040a34'
INDEX_SHA='ab9adaa8407eb78e29d643e5eb7c78afc09dd61b4714f06d40fa7d49e0c70d8d'


def frozen():
    require(tc.sha(SELECTION)==SELECTION_SHA and tc.sha(ROOT/'index.json')==INDEX_SHA,
            'SR11 frozen input changed')
    doc=tc.read(SELECTION)
    require(doc['code']==tc.sha(Path(prior_phase.__file__)),'selector changed')
    choices={name:prior_phase.choose(name) for name in tc.CASES}
    require(doc['rows']==choices and all(x['last_ns']<x['t0_ns'] and x['lag'] in (0,1)
                                        for x in choices.values()),'prefix changed or inconclusive')
    for file,digest in tc.read(ROOT/'index.json')['files'].items():
        require(tc.sha(ROOT/file)==digest,'SR11 results changed')
    require(ts.contract()==tc.read(ROOT/'contract.json'),'model or engine changed')
    return choices


def baseline(name,record,arrays):
    old=tc.read(ROOT/(name+'.json'))
    require(record['metrics']==old['metrics'] and record['braking']==old['braking']
            and record['commands']==old['commands']['sim'],'baseline metrics differ')
    with np.load(ROOT/(name+'.npz'),allow_pickle=False) as ref:
        for key,data in arrays.items():
            np.testing.assert_array_equal(data,ref[key],err_msg=key)


def validate_curves(c,arrays,record):
    # Derive packet times independently of prepare(), from the SR11 native clock.
    _,w=tc.native(tc.SOURCE,c['name'])
    end=c['ticks'].searchsorted(c['end'],'right')
    sl=slice(c['warm'],end)
    ticks=c['ticks'][sl]
    t=w['send_ns']
    stamps=t[t.searchsorted(ticks)-1-record['lag']]
    np.testing.assert_array_equal(arrays['state_age_ns'],ticks-stamps)
    np.testing.assert_array_equal(arrays['tick_ns'],ticks-c['anchor'])
    with np.load(ROOT/(c['name']+'.npz'),allow_pickle=False) as ref:
        for key in arrays:
            if key.startswith('real_') or key in ['imu_ns','state_ns','pre_ns','mode','yaw_input',
                                                  'imu_age_ns','command_names','phase','zero_ns']:
                np.testing.assert_array_equal(arrays[key],ref[key])
    b=ts.trace_metrics(c,arrays)
    require(b==record['braking'] and tc.score_mit(c,arrays['sim_mit'])==record['commands'],
            'braking or command score drift')
    s=record['metrics']['summary']
    np.testing.assert_allclose(b['sim']['tail_deg']-b['real']['tail_deg'],s['error_deg'],rtol=0,atol=1e-12)
    for key,metric in [('yaw','yaw_rmse_deg'),('tilt','tilt_rmse_deg'),('q','leg_q_rmse_rad'),
                       ('wheel','wheel_dq_rmse_rad_s')]:
        delta=arrays['sim_'+key]-arrays['real_'+key]
        np.testing.assert_allclose(np.sqrt(np.mean(delta**2)),s[metric],rtol=0,atol=1e-12)


def evaluate(job):
    name,lag,choice=job
    c=tc.load_case(name)
    card,bot=tc.plant()
    meta,w=tc.native(tc.SOURCE,name)
    require(c['t0']==choice['t0_ns'] and meta['native_sha256']==c['meta']['native_sha256']
            and c['reference']['fingerprint']==tc.dyn.model_fingerprint(bot),'wrong trial or plant')
    _,stamps,prior=prepare(c,w,lag)
    cmds,sim=rollout(c,w,lag,card,bot,c['end'])
    # Repeat with poisoned future measurements, including all native rows from t0 onward.
    if lag==1:
        masked=ts.scrub(c)
        for key in ('q','dq'):
            w[key][w['send_ns']>=c['t0']]=np.nan
        repeated,other=rollout(dict(masked,ids=c['ids']),w,lag,card,bot,c['end'])
        np.testing.assert_array_equal(cmds,repeated)
        for key in sim:
            np.testing.assert_array_equal(sim[key],other[key])
    score,v=tc.compare(c['meta'],c['anchor'],c['real'],sim)
    ts.enrich(v,c['anchor'],c['real'],sim)
    v={k:x for k,x in v.items() if '_geometry_' not in k}
    sl=slice(c['warm'],c['warm']+len(cmds))
    ticks=c['ticks'][sl]
    v.update(zero_ns=np.int64(c['bounds'][3]-c['anchor']),tick_ns=ticks-c['anchor'],
             mode=c['mode'][sl],yaw_input=c['yaw'][sl],state_age_ns=ticks-stamps[sl],
             imu_age_ns=ticks-c['imu_time'][sl],phase=c['phase'][sl],sim_mit=cmds,
             command_names=np.array(ts.Actor().names),real_mit=c['actual'][sl])
    braking=ts.trace_metrics(c,v)
    issues=list(score['summary']['screen_failures'])
    if not braking['sim']['tail_still']:
        issues.append('tail_not_still')
    record=dict(case=name,lag=lag,selected=lag==choice['lag'],scope='development_only',independent=False,
                trial_status=meta['trial']['execution_status'],physical_transfer=False,metrics=score,
                braking=braking,commands=tc.score_mit(c,cmds),issues=issues,warm=c['warm'],
                input_sha256=meta['native_sha256'],se2_sha256=c['aux']['npz_sha256'],
                anchor_ns=c['anchor'],t0_ns=c['t0'],end_ns=c['end'],scored_ticks=len(cmds),
                history_ns=None if prior is None else int(stamps[c['warm']]),
                age_median_ms=float(np.median(v['state_age_ns'])/MS),
                checked_mit_replay=True,checked_poison_replay=bool(lag),checked_sr11=not lag)
    if not lag:
        baseline(name,record,v)
    validate_curves(c,v,record)
    return record,v


HEADER=('试次 回退包数 静立预选 反馈包龄中位数_ms 实机末角_deg 仿真末角_deg 末角差_deg '
        '回零时角差_deg 回零后变化差_deg 航向RMSE_deg 倾角RMSE_deg 腿位RMSE_rad 轮速RMSE_rad_s '
        '实机中段_deg_s 仿真中段_deg_s 实机回零变化_deg 仿真回零变化_deg 实机静止起点_ms 仿真静止起点_ms 未通过项')


def rows(records):
    for r in records:
        s=r['metrics']['summary']
        b=r['braking']
        yield [r['case'],r['lag'],'是' if r['selected'] else '否',r['age_median_ms'],
               s['real_end_deg'],s['sim_end_deg'],s['error_deg'],b['error_before_zero_deg'],
               b['brake_delta_error_deg'],s['yaw_rmse_deg'],s['tilt_rmse_deg'],s['leg_q_rmse_rad'],
               s['wheel_dq_rmse_rad_s'],b['real']['cruise_deg_s'],b['sim']['cruise_deg_s'],
               s['real_delta_after_zero_deg'],s['sim_delta_after_zero_deg'],
               b['real']['first_quiet_ms'],b['sim']['first_quiet_ms'],','.join(r['issues'])]


def aggregate(records):
    def summarize(group):
        require(sorted(r['case'] for r in group)==sorted(tc.CASES),'incomplete cohort')
        def mean(key):
            return float(np.mean([abs(r['metrics']['summary'][key]) for r in group]))
        return dict(mean_abs_terminal_deg=mean('error_deg'),mean_yaw_rmse_deg=mean('yaw_rmse_deg'),
                    mean_wheel_rmse_rad_s=mean('wheel_dq_rmse_rad_s'),
                    mean_abs_brake_delta_error_deg=float(np.mean([abs(r['braking']['brake_delta_error_deg'])
                                                                for r in group])),
                    failed=sum(bool(r['issues']) for r in group))
    return dict(latest=summarize([r for r in records if not r['lag']]),
                fixed_by_prefix=summarize([r for r in records if r['selected']]),
                sensitivity_only=summarize([r for r in records if r['lag']]))


def run(folder):
    choices=frozen()
    script_sha=tc.sha(Path(__file__))
    require(not folder.exists(),'destination exists')
    jobs=[(case,lag,choices[case]) for lag in (0,1) for case in tc.CASES]
    with ProcessPoolExecutor(4) as pool:
        outputs=list(pool.map(evaluate,jobs))
    require(choices==frozen() and script_sha==tc.sha(Path(__file__)),'inputs changed during run')
    summary=aggregate([rec for rec,_ in outputs])
    folder.mkdir(parents=True,exist_ok=False)
    records=[]
    for rec,curves in outputs:
        base=folder/(rec['case']+f"_lag{rec['lag']}")
        np.savez_compressed(base.with_suffix('.npz'),**curves)
        rec['npz_sha256']=tc.sha(base.with_suffix('.npz'))
        ts.write(base.with_suffix('.json'),rec)
        records.append(rec)
    ts.table(folder,'采样相位对照',HEADER,rows(records))
    ts.write(folder/'index.json',dict(scope='development_only',independent=False,physical_transfer=False,
             source_sha256=script_sha,sr11_sha256=INDEX_SHA,selection_sha256=SELECTION_SHA,selection=choices,
             summary=summary,files={p.name:tc.sha(p) for p in folder.iterdir()}))


def check(folder):
    choices=frozen()
    ix=tc.read(folder/'index.json')
    require(ix['selection']==choices and ix['selection_sha256']==SELECTION_SHA and ix['sr11_sha256']==INDEX_SHA
            and ix['source_sha256']==tc.sha(Path(__file__)) and not ix['independent']
            and not ix['physical_transfer'] and ix['scope']=='development_only','verification context drift')
    records=[]
    files={'采样相位对照.csv'}
    for lag in (0,1):
        for name in tc.CASES:
            c=tc.load_case(name)
            base=folder/(name+f'_lag{lag}')
            js,npz=base.with_suffix('.json'),base.with_suffix('.npz')
            files.update([js.name,npz.name])
            r=tc.read(js)
            with np.load(npz,allow_pickle=False) as f:
                v=dict(f)
            selected=choices[name]['lag']==lag
            require(r['npz_sha256']==tc.sha(npz) and r['lag']==lag and r['case']==name
                    and r['selected']==selected and r['trial_status']=='aborted' and r['scope']=='development_only'
                    and r['input_sha256']==c['meta']['native_sha256'] and r['se2_sha256']==c['aux']['npz_sha256']
                    and r['anchor_ns']==c['anchor'] and r['t0_ns']==c['t0'] and r['end_ns']==c['end']
                    and r['scored_ticks']==len(v['tick_ns'])==len(v['sim_mit']),'record drift')
            validate_curves(c,v,r)
            if lag==0:
                baseline(name,r,v)
            first=int(v['tick_ns'][0]-v['state_age_ns'][0]+c['anchor'])
            require(r['history_ns']==(first if first<c['t0'] else None),'invalid history')
            records.append(r)
    require(ix['summary']==aggregate(records) and ix['files']=={k:tc.sha(folder/k) for k in files},
            'digest or summary drift')
    with (folder/'采样相位对照.csv').open(encoding='utf-8-sig',newline='') as f:
        expected=[HEADER.split()]+[['' if x is None else str(x) for x in row] for row in rows(records)]
        require(list(csv.reader(f))==expected,'table drift')
    print(folder)
    print(ix['summary'])
    for row in rows(records):
        print(*row)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true',help='read existing results only')
    parser.add_argument('--folder',type=Path,default=DEST)
    args=parser.parse_args()
    if not args.check:
        run(args.folder)
    check(args.folder)
