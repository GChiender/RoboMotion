"""Paired graph and braking effects, always computed on the same map and clip."""
from pathlib import Path
import csv,json,sys
import numpy as np
from s2r_rgb.inputs import require,sha,write,jsonl
from s2r_recheck.rgb_report import csv_write
from .rgb_sim import CASES, ROOT
from .rgb_gate import MS, STEP, METHODS


def spread(v):
    return dict(n=len(v),lo=min(v),hi=max(v),p50=float(np.median(v)))


def summarize(rows):
    y={f:spread([r[f] for r in rows]) for f in ('initial_mps','trigger_mps','tail_ms','quiet_ms',
                                               'total_ms','peak_m','from_stamp_m')}
    return dict(n=len(rows),**y,**{k:sum(x[k] for x in rows) for k in
                ('braked','after_release','after_request','graph_conflicts','full_grants',
                 'reused_grants','budget_overlap')})


def calculate(folder):
    def read(stem):return json.loads((folder/(stem+'.json')).read_bytes())
    old=read('routes');pilot=read('results');all_runs=old+pilot
    by={(r['id'],r['case'],r['method']):r for r in all_runs}
    require(len(by)==432,'layout or mode')
    source=jsonl(folder/'fused2.jsonl')
    paired=[];traces=[]
    for a in all_runs:
        if a['method']!='early':continue
        name=a['id'];case=a['case']
        m=by[name,case,'strict'];base=by[name,case,'legacy']
        require(len({(r['trigger_ms'],r['initial_mps'],r['clock_ns']) for r in (a,m,base)})==1,'matched start')
        values=dict(id=name,case=case,batch=a['batch'],initial_mps=a['initial_mps'])
        for r in (base,m,a):
            n=r['method']
            values[n+'_veto_ms']=r['decision_ms']
            values[n+'_total_ms']=r['total_ms']
            values[n+'_peak_mm']=1000*r['from_stamp_m']
            if case=='imu' and name in ('P23','P29'):
                with np.load(folder/'routes'/(name+'-'+n+'-imu.npz')) as f:
                    i=r['trigger_ms']//20
                    q=f['plant'][i:]
                    speed=np.linalg.norm(q[:,7:9],axis=1)
                    yaw=abs(q[:,12])
                    xy=np.linalg.norm(q[:,:2]-f['plant'][i-1,:2],axis=1)
                    run=0
                    for j,(v,w,x) in enumerate(zip(speed,yaw,xy),1):
                        run=run+20 if v<=.01 and w<=.05 else 0
                        traces.append(dict(id=name,method=n,t_end_ms=j*20,speed_mps=v,yaw_rad_s=w,
                                    displacement_mm=x*1000,continuous_ms=run,quiet=run>=500))
                    require(next(z['t_end_ms'] for z in traces if z['id']==name and z['method']==n
                              and z['quiet'])==r['total_ms'],'quiet interval')
        for r in [base,m]:
            prefix=r['method']+'_minus_early_'
            values.update({prefix+'veto_ms':r['decision_ms']-a['decision_ms'],
                  prefix+'quiet_at_ms':r['total_ms']-a['total_ms'],
                  prefix+'peak_mm':(r['from_stamp_m']-a['from_stamp_m'])*1000})
        paired.append(values)
    csv_write(folder/'paired.csv',paired)
    csv_write(folder/'P23_P29_curve.csv',traces)
    effects={}
    for case,k in CASES.items():
        subset=[z for z in paired if z['case']==case]
        item=source[k]
        lead=[(x[0]-item['stamp_ns'])/MS for x in item['early']]
        output=dict(batch=k,count=len(subset),masked=case=='loss',
                first_alarm_ms=min(lead) if lead else None,full_ms=item['age_ns']/MS,
                rx_ms=(item['received_ns']-item['stamp_ns'])/MS,
                observed_veto_ms={m:sorted(set(z[m+'_veto_ms'] for z in subset)) for m in METHODS})
        for control in ('legacy','strict'):
            prefix=control+'_minus_early_'
            s=[x[prefix+'quiet_at_ms'] for x in subset]
            output[control+'_minus_early']=dict(quiet_at_ms=spread(s),faster=sum(v>0 for v in s),
                    unchanged=sum(v==0 for v in s),slower=[z['id'] for z,t in zip(subset,s) if t<0],
                    peak_mm=spread([z[prefix+'peak_mm'] for z in subset]))
        effects[case]=output
    cold=read('cold')['results'];original=read('cadence')['results']
    with (folder/'legacy_graph.csv').open(encoding='utf-8-sig') as f:cadence=list(csv.DictReader(f))
    for group in (old,pilot):
        require(all(r['braked'] for r in group),'braking unresolved')
    result=dict(evidence='V10 archived delivery injected in first leg only, not a field trial',
             complete_route=False,hardware=False,physical_trials=len(all_runs)+len(cold)+len(original),
             moving={label:{m:summarize([z for z in rows if z['method']==m]) for m in METHODS}
                     for label,rows in [('P01_P30',old),('P31_P36',pilot),('combined',all_runs)]},
             effects=effects,cold_20ms=cold,cold_200ms=original,paired_scheduler=dict(n=len(cadence),
                    ticks=sum(int(x['matched_requests']) for x in cadence),
                    graph_calls=sum(int(x['graph_calls']) for x in cadence)),
             phase=read('phase')['stats'],
             code={str(p.relative_to(ROOT)):sha(p) for p in sorted(Path(__file__).parent.glob('rgb*.py'))})
    write(folder/'report.json',result)
    print('trials',result['physical_trials'],'paired',len(paired),'speed detail',len(traces))


if __name__=='__main__':calculate(Path(sys.argv[1]))
