"""Separate the number of physical cores from the detector hand-off; no truth-based rescheduling."""
from pathlib import Path
import json,sys
from s2r_headstart import proof as old
from s2r_headstart.pins import FRESH
from .core import HERE,PARENT,PIN,read,save,sha,require
from .interval import check
from s2r_isolation.score import timeline,MS,pct,FIELDS
from s2r_isolation.trace import phase,resource
from statistics import median
ORDER=[(2,0),(4,0),(4,1),(4,1),(4,0),(2,0),(4,1)]
FLAGS=['first0_alarm','first2_alarm','full0_alarm','full2_alarm']
def inputs(src):
    prior=PARENT/'实测'
    require(sha(PARENT.parent/'SHA256SUMS')==PIN and sha(prior/'整场.csv')==FRESH,'unbound baseline')
    raw,events,frames=old.sources(prior)
    meta=json.loads((src/'环境.json').read_text())
    a=json.loads((prior/'环境.json').read_text())
    require(meta['source']==FRESH and meta['manifest']==a['manifest'] and meta['plan']==sha(HERE/'plan.md'),'source')
    require(meta['code']=={k:sha(Path(__file__).with_name(k+'.py')) for k in ('core','measure','engine','pipeline')},'source code')
    p=meta['physical']
    require(p['8']==p['9'] and p['10']==p['11'] and len({p[str(k)] for k in (8,10,12,14)})==4,'CPU topology')
    for x,y in zip(meta['models'],a['models'],strict=True):
        require(all(x[k]==y[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max'))
            and all(x[k][f]==y[k][f] for k in ('main','aux') for f in ('before','after','fused')),'weights or graphs')
    return raw,events,frames

def metric(r):
    t=lambda k:int(r[k+'_ns'])
    onset=[t('initial'+s)-t('due') for s in ('0','2') if int(r['first'+s+'_alarm'])]
    out=old.annotate(r)
    out.update(alarm=min(onset) if onset else None,primary=t('primary')-t('resume'),
        from_native=t('feature')-t('native'),lane_tail=t('feature')-t('initial2'),
        early_crop=int(int(r['parallel']) and int(r['crops']) and t('released')<t('initial2')),
        copy_wait=t('released')-t('copied') if int(r['parallel']) else None,
        prep_wait=t('released')-t('prepared') if int(r['parallel']) else None)
    return out

def audit(src,setup,n,raw,truth):
    cores,arm=ORDER[n]
    original,events,frames=setup
    start=7682 if n<6 else -8
    old.check(raw,original,events,start,1)
    mask='8,10,12,14' if cores==4 else '8,9,10,11'
    require(all(check(x,arm,mask) for x in raw),'branch order')
    for x,t in zip(raw,truth,strict=True):
        require(x['seq']==t['seq'] and x['due_ns']==t['due_ns'] and x['rear_due_ns']==t['rear_due_ns']
          and x['front_due_ns']==t['front_due_ns'],'input order')
    stamps=[int(x['due_latency_ns']) for x in raw]
    if n<6:
        ticks=timeline(frames[:start+392],stamps,start)[8:]
    else:
        ticks=timeline(frames,stamps[8:])
    for i,(t,r,w) in enumerate(zip(ticks,raw[8:],truth[8:],strict=True)):
        t.update(**metric(r),window=n,cores=cores,parallel=arm,measure_seq=int(r['seq']),
             transfer_seq=frames[t['seq']-7][7],changes=sum(r[k]!=w[k] for k in FIELDS),
             flags=sum(r[k]!=w[k] for k in FLAGS),crops=int(r['crops']),diff_crop=int(r['crops']!=w['crops']),
             phases_late=len(phase(t['previous_ns'],t['commit_ns'])))
        require(t['adjustment']+t['launch']+t['device']+t['tail']==t['latency_ns'],'path accounting')
    result=summary(str(n),ticks)
    result.update(cores=cores,parallel=arm,
        changed_warm=sum(x[k]!=y[k] for x,y in zip(raw[:8],truth[:8]) for k in FIELDS+FLAGS+['crops']),
        start=int(raw[0]['origin'])+int(raw[0]['submit_ns']),end=int(raw[-1]['origin'])+int(raw[-1]['finish_ns']))
    if (src/'资源.csv').is_file():result.update(resource(result,read(src/'资源.csv')))
    return result,ticks

def summary(name,ticks):
    values=lambda k:[t[k] for t in ticks if t[k] is not None]
    expired=[t for t in ticks if t['late']]
    total=lambda k:sum(values(k))
    alarm=values('alarm')
    return dict(name=name,pairs=len(ticks),late=len(expired),first_ms=expired[0]['deadline_ns']//MS if expired else None,
        slack=min(values('slack_ns')),sensitive=sum(x['phases_late']>0 for x in ticks),phase_total=total('phases_late'),
        changes=total('changes'),flags=total('flags'),diff_crop=total('diff_crop'),crops=total('crops'),early_crop=total('early_crop'),
        alerts=len(alarm),alarm95=pct(alarm,95) if alarm else None,median=pct(values('latency_ns'),50),
        p95=pct(values('latency_ns'),95),maximum=max(values('latency_ns')),device95=pct(values('device'),95),
        lane_tail50=pct(values('lane_tail'),50),launch95=pct(values('launch'),95),focus=next(t['slack_ns'] for t in ticks if t['seq']==8069))

def windows(src,setup,partial=False):
    baseline=read(PARENT/'实测/窗口5.csv')
    items=[];ticks=[]
    for n in range(6):
        f=src/('窗口%d.csv'%n)
        if partial and not f.is_file():break
        info,d=audit(src,setup,n,read(f),baseline)
        items.append(info)
        ticks.extend(d)
    return items,ticks

def inspect(src,setup=None):
    if setup is None:setup=inputs(src)
    baseline=read(PARENT/'实测/整场.csv')
    info,ticks=audit(src,setup,6,read(src/'整场.csv'),baseline)
    prev=old.inspect(PARENT/'实测')[1][1]
    for a,b in zip(prev,baseline[8:],strict=True):
        a.update(**metric(dict(b,parallel='0')),flags=0,diff_crop=0)
    return [(summary('original',prev),prev),(info,ticks)]

def compare(a,b,keys):
    require(len(a)==len(b) and [x['seq'] for x in a]==[x['seq'] for x in b],'unequal trials')
    diffs=[x['latency_ns']-y['latency_ns'] for x,y in zip(a,b)]
    def delta(k):
        left=[x[k] for x in a if x[k] is not None]
        right=[x[k] for x in b if x[k] is not None]
        return pct(right,95)-pct(left,95) if left and right else None
    return dict(pair=keys,pairs=len(a),faster=sum(x>0 for x in diffs),saving=median(diffs),
        p95_delta=delta('latency_ns'),alarm_p95_delta=delta('alarm'),launch_delta=delta('launch'),device_delta=delta('device'))

def build(src,out):
    setup=inputs(src)
    items,detail=windows(src,setup)
    windows_by_index=[[r for r in detail if r['window']==i] for i in range(6)]
    pairs=[compare(windows_by_index[i],windows_by_index[j],str(i)+'-'+str(j)) for i,j in [(0,1),(5,4),(1,2),(4,3)]]
    (a,original),(b,now)=inspect(src,setup)
    pairs.append(compare(original,now,'full'))
    changes=[];phases=[]
    for x,y in zip(original,now,strict=True):
        require(all(x[k]==y[k] for k in ('seq','rx_ns','measure_seq','previous_ns','deadline_ns','adjustment')),'paired clocks')
        y.update(old_ns=x['latency_ns'],old_slack=x['slack_ns'],old_late=x['late'],old_phases=x['phases_late'],
            old_device=x['device'],old_launch=x['launch'],old_tail=x['tail'],old_alarm=x['alarm'])
        if x['phases_late'] or y['phases_late'] or y['flags'] or y['changes'] or y['diff_crop']:changes.append(y)
    for m,rows in [(a,original),(b,now)]:
        for i in range(20):
            late=[x['seq'] for x in rows if i in phase(x['previous_ns'],x['commit_ns'])]
            phases.append(dict(name=m['name'],ms=i,late=len(late),first=late[0] if late else None))
    out.mkdir()
    for name,value in [('短窗',items),('短窗计时',detail),('对照',pairs),('整场',[{k:v for k,v in row.items() if k in a}
          for row in (a,b)]),('逐对',now),('相位',phases),('敏感',changes)]:save(out/(name+'.csv'),value)
    print(a,b,sep='\n')

if __name__=='__main__':
    src=Path(sys.argv[1])
    if len(sys.argv)==2:
        for item in windows(src,inputs(src),True)[0]:
            print(*[item[k] for k in ('name','cores','parallel','late','slack','changes','flags','diff_crop','p95','alarm95','focus')])
    else:build(src,Path(sys.argv[2]))
