"""Bind measurement to one monotone, full-rate camera input history before simulating."""
from pathlib import Path
import json,sys
from . import source
from .source import HERE,BASE,PIN,sha,require
from s2r_continuum import endurance as prior
from s2r_continuum.core import save,read
from s2r_sameworld.run import CLOCK as LEGACY
from s2r_continuum.trial import expiration
from s2r_sameworld.relay import write
N=17940
STOP=13456
RAW=HERE/'长测'
OUT=HERE/'时钟'
REFERENCE=BASE/'长测'
def load(p):return json.loads(p.read_text())

def bind(rows,frozen,arm):
    require(arm in ('legacy','cut','full') and len(frozen)==(STOP if arm=='legacy' else N),'duration')
    verified=prior.bind(rows,frozen)
    require(verified[STOP-2][2]<=900000000000<verified[STOP-1][2],'15 minute boundary')
    if arm=='legacy':return verified
    require(verified[-2][2]<=source.END<verified[-1][2],'20 minute boundary')
    return verified[:STOP] if arm=='cut' else verified

def tables(path):
    return [tuple(int(row[k]) for k in prior.CLOCK) for row in read(path)]

def measured(folder):
    raw=folder/'整场.csv'
    loghash=sha(raw)
    env=load(folder/'环境.json');old=load(REFERENCE/'环境.json')
    plan=load(folder/'计划.json')
    require(plan==dict(end_ns=source.END,pairs=N,last_rear_ns=1200012617000,previous=PIN,
        old_source=sha(Path(source.origin.__file__)),source=sha(Path(source.__file__)),
        plan=sha(HERE/'plan.md'),inputs=sha(folder/'输入.csv'),device=False),'scope')
    for k in ('manifest','source','physical','code','base','plan'):require(old[k]==env[k],k)
    require(env['code']=={k:sha(Path(prior.__file__).with_name(k+'.py')) for k in
            ('long_engine','core','pipeline','long_measure','long_source')},'worker changed')
    for m,n in zip(old['models'],env['models'],strict=True):
        require(all(m[k]==n[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max')) and
            all(m[k][i]==n[k][i] for k in ('main','aux') for i in ('before','after','fused')),'model')
    frames,due,sides,ids=source.stream()
    require(env['input_sha']==plan['inputs'] and source.origin.model_inputs(folder/'输入.csv')==(due,sides,ids),'raw schedule')
    data=read(raw);reference=read(REFERENCE/'整场.csv')
    require(len(reference)==STOP+8 and len(data)==N+8,'length')
    prior.verify(data,'overlap',0,ids,due)
    last=None
    for i,(row,side) in enumerate(zip(data,sides,strict=True)):
        require(int(row['early'])==1 and prior.valid(row,side,last) and prior.check(row,1,'8,10,12,14'),'timing')
        last=int(row['feature_ns'])
        if i<len(reference):
            require(all(row[k]==reference[i][k] for k in ('seq','due_ns','rear_due_ns','front_due_ns')),'pair order')
        if i<8:require(prior.comparison(row,reference[i])==(0,0,0),'warm-up')
    ticks=prior.timeline(frames,[int(x['due_latency_ns']) for x in data[8:]])
    for i,(tick,row) in enumerate(zip(ticks,data[8:],strict=True)):
        delta=prior.comparison(row,reference[i+8] if i<STOP else None)
        tick.update(**prior.metric(row),measure_seq=ids[i+8],transfer_seq=frames[i][7],changes=delta[0],flags=delta[1],
              crops=int(row['crops']),diff_crop=delta[2],phases_late=len(prior.phase(tick['previous_ns'],tick['commit_ns'])))
        require(tick['adjustment']+tick['launch']+tick['device']+tick['tail']==tick['latency_ns'],'elapsed')
    require(loghash==sha(raw),'changed during review')
    return ticks

def compare(ticks,other):
    b=read(other)
    require(len(ticks)==len(b)==N,'incomplete independent trace')
    for x,y in zip(ticks,b,strict=True):
        for key in x:
            require(str(x[key])==str(y[key]) if x[key] not in ('',None) else y[key] in ('',None),
                f"independent mismatch {x['seq']} {key}")
    return dict(pairs=len(ticks),columns=len(ticks[0]),sha256=sha(other))

def export():
    ticks=measured(RAW)
    report=[prior.portion(name,rows) for name,rows in [('all',ticks),('prefix',ticks[:STOP]),('tail',ticks[STOP:])]]
    expected=[tuple(r[k] for k in prior.CLOCK) for r in ticks]
    bind(expected,expected,'full')
    first=next((r['deadline_ns']//1000000 for r in ticks if r['late']),None)
    require(expiration(expected)==first,'inconsistent first overdue frame')
    OUT.mkdir()
    save(OUT/'逐对.csv',ticks)
    save(OUT/'汇总.csv',report)
    save(OUT/'截断.csv',ticks[:STOP])
    write(OUT/'来源.json',dict(source=sha(RAW/'整场.csv'),clock=sha(OUT/'逐对.csv'),cut=sha(OUT/'截断.csv'),
        code=sha(Path(__file__)),previous=LEGACY,pairs=len(ticks),first_late=first,late=report[0]['late'],
        prefix_equal=all(report[1][k]==0 for k in ('changes','flags','diff_crop'))))
    print(report,flush=True)

def load_tape(arm):
    if arm=='legacy':
        path=BASE/'延长/逐对.csv'
        require(sha(path)==LEGACY,'old clock')
        return bind(tables(path),prior.parse(path),'legacy'),LEGACY,sha(REFERENCE/'整场.csv')
    require(arm in ('full','cut'),'clock profile')
    state=load(OUT/'来源.json')
    path=OUT/'逐对.csv';old=OUT/'截断.csv'
    require(sha(path)==state['clock'] and state['source']==sha(RAW/'整场.csv')
          and sha(old)==state['cut'] and sha(Path(__file__))==state['code'],'timing receipt')
    ticks=measured(RAW)
    exp=[tuple(t[k] for k in prior.CLOCK) for t in ticks]
    used=bind(tables(path),exp,arm)
    if arm=='cut':require(tables(old)==used,'changed prefix')
    return used,state['clock' if arm=='full' else 'cut'],state['source']

def cross():
    ticks=read(OUT/'逐对.csv')
    results=compare(ticks,HERE.parent/'clock/正式/逐对.csv')
    require(len(load_tape('full')[0])==N,'short frame table')
    print(results)
    return results
if __name__=='__main__':{'export':export,'cross':cross}[sys.argv[1]]()
