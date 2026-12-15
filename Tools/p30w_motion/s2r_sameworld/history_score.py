"""Clock and output identity comparisons for two genuine same-order runs."""
from pathlib import Path
from .history_deadline import audit,series
import json,sys
from s2r_continuum.core import HERE as PRIOR,require,read,sha,save

HERE=PRIOR.parents[1]/'task_p30w_s2r_sameworld/history'
OLD=PRIOR/'长测'
PIN='bf766c289743d2a8bea48d62dfde3c7e1a4ddb6c97b6963939eea788e8496c27'
INPUT='97c6359456e24a02d4da4d4ffa287d0440a4201e6f494c1b26fe6cb864c67cc4'
REC='ee34fcc98dd15b096dcac8755d0ea2036eb11803f43ea2ff5cd6e83a45c1b299'
FLAGS=['first0_alarm','first2_alarm','full0_alarm','full2_alarm']

def paired(x,y,n):
    """n is the ordinal after preheat. Absolute input IDs alone cannot establish history."""
    for k,v in dict(index=n,order=n+8,seq=(4473+n)%5301,warm=int(n<0)).items():
        require(int(x[k])==int(y[k])==v,'position')
    for k in ('due_ns','rear_due_ns','front_due_ns'):
        require(x[k]==y[k],'release')
    def differences(keys):return sum(x[k]!=y[k] for k in keys)
    row=dict(index=n,seq=n+7,jpeg=x['seq'],terminal=differences(('terminal0','terminal2')),
             detail=differences(('detail0','detail2')),flags=differences(FLAGS),crop_change=int(x['crops']!=y['crops']))
    row['changed']=int(any(row[k] for k in ('terminal','detail','flags','crop_change')))
    for label,item in [('base',x),('early',y)]:
        require(all(str(item[k]) in ('0','1') for k in FLAGS),'bad flags')
        t=lambda key:int(item[key+'_ns'])-int(item['due_ns'])
        alarms=[t('initial'+k) for k in ('0','2') if int(item['first'+k+'_alarm'])]
        require(t('initial0')>=0 and t('initial0')<=t('initial2')<=t('finish')==int(item['due_latency_ns']),'output time')
        row[label+'_alarm']=min(alarms,default=None)
        row[label+'_full']=t('finish')
        row[label+'_crops']=int(item['crops'])
        for k in ('0','2'):row[label+'_initial'+k]=t('initial'+k) if int(item['first'+k+'_alarm']) else None
    return row

def check_meta(src):
    import s2r_continuum.core as core
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN and sha(OLD/'输入.csv')==INPUT and sha(OLD/'整场.csv')==REC,'frozen input')
    digests={k:v for v,k in (line.split('  ',1) for line in (PRIOR.parent/'SHA256SUMS').read_text().splitlines())}
    for rel in ('长测/环境.json','长测/资源.csv','循环/同图.csv','循环/小计.csv','实测/整场.csv','实测/资源.csv'):
        file=PRIOR/rel
        require(sha(file)==digests[str(file.relative_to(PRIOR.parents[2]))],'stale path '+rel)
    m,old=[json.loads((p/'环境.json').read_text()) for p in (src,OLD)]
    require(m['prior']==PIN and m['input_sha']==INPUT and m['base']==REC and m['manifest']==old['manifest'] and
        m['plan']==sha(HERE/'plan.md') and m['parallel']==0,'experiment registration')
    req={tag:sha(Path(__file__).with_name(tag+'.py')) for tag in ('history','history_measure')}
    for tag in ('long_engine','long_measure','long_source'):
        req[tag]=sha(Path(core.__file__).with_name(tag+'.py'))
    require(req==m['code'],'source')
    require(m['physical']=={str(i):old['physical'][str(i)] for i in (8,10,12,14)} and
            len(set(m['physical'].values()))==4,'physical CPUs')
    require(len(m['models'])==2,'models')
    for v,w in zip(m['models'],old['models'],strict=True):
        require(all(v[k]==w[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max'))
            and all(v[k][f]==w[k][f] for k in ('main','aux') for f in ('before','after','fused')),'detectors')
    return m

def compare_runs(src):
    from s2r_continuum import auditclock,endurance,interval,long_source
    from s2r_headstart.integrity import valid
    from s2r_isolation.score import timeline,verify
    check_meta(src)
    old_ticks=endurance.compute(OLD)
    frames,dues,sides,ids=long_source.stream()
    base=read(src/'整场.csv')
    early=read(OLD/'整场.csv')
    verify(base,'overlap',0,ids,dues)
    prev=None
    for r,events in zip(base,sides,strict=True):
        require(int(r['early'])==1 and valid(r,events,prev) and interval.check(r,0,'8,10,12,14'),'baseline order')
        prev=int(r['feature_ns'])
    pairs=[paired(x,y,i-8) for i,(x,y) in enumerate(zip(base,early,strict=True))]
    require(len(pairs)==13464,'length')
    new_ticks=timeline(frames,[r['base_full'] for r in pairs[8:]])
    for records,ticks in [(base,new_ticks),(early,old_ticks)]:
        require([tuple(r[k] for k in endurance.CLOCK) for r in ticks]==auditclock.independent(records[8:]),'timing')
    for row,x,y in zip(pairs[8:],new_ticks,old_ticks,strict=True):
        require(all(x[k]==y[k] for k in ('seq','rx_ns','previous_ns','deadline_ns')) and row['seq']==x['seq'],'input timeline')
        for k in ('deadline_ns','previous_ns','rx_ns'):row[k]=x[k]
        for name,r in [('base',x),('early',y)]:
            for k in ('slack_ns','commit_ns','late'):row[name+'_'+k]=r[k]
            row[name+'_phases_late'],row[name+'_phase_bits']=audit(r)
    return pairs[:8],pairs[8:]

def summarize(segment,data):
    from s2r_isolation.score import pct
    v=dict(segment=segment,pairs=len(data),**{k:sum(r[k] for r in data) for k in ('changed','terminal','detail','flags','crop_change')})
    for arm in ('base','early'):
        values=lambda k:[r[arm+'_'+k] for r in data if r[arm+'_'+k] is not None]
        late=[r for r in data if r[arm+'_late']]
        v.update({arm+'_'+k:value for k,value in dict(late=len(late),first_ms=late[0]['deadline_ns']//10**6 if late else None,
            min_slack=min(values('slack_ns')),sensitive=sum(n>0 for n in values('phases_late')),crops=sum(values('crops')),
            first_count=len(values('alarm')),first_p95=pct(values('alarm'),95) if values('alarm') else None,
            full_p95=pct(values('full'),95),full_max=max(values('full'))).items()})
    return v

def timing(segment,data,key):
    from s2r_isolation.score import pct
    matches=[(r['base_'+key],r['early_'+key]) for r in data if r['base_'+key] is not None and r['early_'+key] is not None]
    deltas=[b-a for a,b in matches]
    def p(data,k):return pct(data,k) if data else None
    old=p([a for a,_ in matches],95)
    current=p([b for _,b in matches],95)
    return dict(segment=segment,output=key,paired=len(matches),base95=old,early95=current,
        p95_delta=None if not matches else round(current-old,2),median_delta=p(deltas,50),
        early_faster=sum(d<0 for d in deltas),early_slower=sum(d>0 for d in deltas),p95_delta_pairs=p(deltas,95))

def run(src,out):
    warm,pairs=compare_runs(src)
    out.mkdir()
    groups=[('all',pairs),('prefix',pairs[:8074]),('suffix',pairs[8074:])]
    save(out/'预热.csv',warm)
    save(out/'同序.csv',pairs)
    stats=[summarize(s,rows) for s,rows in groups]
    save(out/'同序汇总.csv',stats)
    save(out/'相位.csv',[r for tag,rows in groups for r in series(tag,rows)])
    save(out/'时延.csv',[timing(tag,rows,k) for tag,rows in groups for k in ['alarm','initial0','initial2','full']])
    for r in stats:print(r)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
