"""A pair is comparable only when both simulation runs match until station 2."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import json,sys
import numpy as np
from s2r_unseen.atlas import trace,frame,csv_out
from s2r_lighting.rating import matched
from s2r_scenecam.agent import accepted
from .agent import rows,MAIN,ALT,bank,GROUPS,evidence,load,sha,require
from .rooms import HERE,write
from .predict import suggest

def images(root,g,r):
    folder=root/g/r['batch']/'medium'/r['kind']/'lookout/mask/alert'
    p=folder/(r['site']+'-rgb.npz')
    require(sha(p)==r['rgb'],'rgb')
    return np.load(p)

def pair(inputs):
    g,s,a,b,av,bv=inputs
    x=trace(MAIN,a)
    a_shots=evidence(MAIN,a,av)
    y=None
    result=dict(site=s,scenario=g,shared_ms=None,second_ms=None,split=None,identical_images=None)
    if b:
        y=trace(ALT,b)
        b_shots=evidence(ALT,b,bv)
        require(len(a_shots)>=2 and len(b_shots)>=2 and a['provider']==b['provider'] and a['kind']==b['kind'],'pair')
        for j,k in zip(a_shots[:2],b_shots[:2]):
            require((j.station,j.seen,j.used,j.digest)==(k.station,k.seen,k.used,k.digest),'early photos')
        t=a_shots[1].used
        with np.load(MAIN/a['source']) as p,np.load(ALT/b['source']) as q:
            match=matched(p,q)
        result.update(shared_ms=20*match['count'],second_ms=t,split=match['difference'])
        require(t<=result['shared_ms'] and result['split']=='requested','unexpected divergence')
    if x['unknown'] or y:
        with images(MAIN,g,a) as z:
            c=z['clock']
            rgb=z['rgb']
            bad=np.flatnonzero(c[:,3]==2)
            require(len(bad)==x['unknown'],'unknown frames')
            if len(bad):
                i=bad[0];x.update(stamp=int(c[i,0]),camera=int(c[i,1]),image=frame(rgb[i]))
            if y:
                with images(ALT,g,b) as f:
                    n=int((c[:,0]<result['shared_ms']).sum())
                    require(n>0 and np.array_equal(c[:n],f['clock'][:n]) and np.array_equal(rgb[:n],f['rgb'][:n]),'changed input')
                    result['identical_images']=n
    if b and y['unknown']:
        with images(ALT,g,b) as z:
            c=z['clock'];bad=np.flatnonzero(c[:,3]==2)
            require(len(bad)==y['unknown'],'unknown alt frames')
            i=bad[0];y.update(stamp=int(c[i,0]),camera=int(c[i,1]),image=frame(z['rgb'][i]))
    return x,y,result

def trials(g,src):
    r,v=rows(src,g)
    return {a['site']:(a,[k for k in v if k['site']==a['site']]) for a in r}

def collect():
    data=bank()
    for g in GROUPS:
        a,b=trials(g,MAIN),trials(g,ALT)
        require(set(a)==set(data['maps']) and set(b)=={s for s,p in data['proposals'].items() if p['action']=='EAST'},'coverage')
        for s,(x,v) in a.items():
            y,w=b.get(s,(None,None))
            yield g,s,x,y,v,w

def choose(route,a,b):
    require(route in ('EAST','REVIEW','ORIGINAL') and (route=='EAST')==(b is not None),'proposal')
    if route=='REVIEW':return None
    return b if route=='EAST' else a

def generate(dest,n):
    data=bank()
    entries={}
    meta=[]
    for i,r in enumerate(data['table']):
        s=r['site'];m=data['maps'][s]
        p=data['proposals'][s]
        require(suggest(m,data['closures'][s])==p,'proposal changed')
        cohort='challenge' if i>=32 else 'base'
        meta.append(dict(r,cohort=cohort,decision=p['action'],spots=len(p['hazards']),why=p['why']))
        entries[s]=dict(m,cohort=cohort,decision=p['action'],spots=p['hazards'],why=p['why'],events={})
    jobs=list(collect())
    output=[]
    with ProcessPoolExecutor(n) as pool:
        for (x,y,result),(g,s,a,b,_,_) in zip(pool.map(pair,jobs),jobs,strict=True):
            m=entries[s]
            q=choose(m['decision'],a,b)
            passed=int(q is not None and accepted(q))
            m['events'][g]=dict(base=x,alternate=y,screen=passed,shared=result['shared_ms'])
            output.append(dict(result,cohort=m['cohort'],decision=m['decision'],original=int(accepted(a)),
                selected=passed,base_reason=a['reason'],base_hash=a['trace'],base_unknown=int(a['unknown']),
                selected_reason=q['reason'] if q else 'REVIEW',selected_hash=q['trace'] if q else None,
                selected_unknown=int(q['unknown']) if q else None))
    require(len(output)==120 and len(meta)==40 and all(len(v['events'])==3 for v in entries.values()),'missing')
    obj=dict(maps=list(entries.values()),original=sum(r['original'] for r in output),
        selected=sum(r['selected'] for r in output),blocked=sum(r['decision']=='REVIEW' for r in output),
        layouts=sum(all(v['screen'] for v in m['events'].values()) for m in entries.values()))
    dest.mkdir(exist_ok=True)
    from .supplement import compare
    compare(dest)
    from .run import rating
    for row in rating.read(dest/'进站.csv'):
        e=entries[row['site']]['events']['单穿']
        require(e['base']['hash']==row['base_hash'] and e['screen']==0,'arrival evidence')
        e['diagnostic']=row
    csv_out(dest/'布局.csv',meta)
    csv_out(dest/'对照.csv',output)
    write(dest/'轨迹.json',obj)
    print('checked',obj['original'],obj['selected'],obj['blocked'],obj['layouts'])

def render(obj):
    raw=json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return Path(__file__).with_name('view.html').read_text().replace('@@RECORD@@',raw.replace('<',r'\u003c'))
if __name__=='__main__':
    d=Path(sys.argv[1])
    if len(sys.argv)>2:generate(d,int(sys.argv[2]))
    (d.parent/'巡检预判.html').write_text(render(load(d/'轨迹.json')))
