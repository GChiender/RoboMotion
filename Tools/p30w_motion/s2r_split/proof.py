"""Verify fresh raw clocks against the previous tape independently of sim results."""
from pathlib import Path
import json,sys
from s2r_isolation.score import verify,timeline,observations,batch,FIELDS,MS,pct
from s2r_isolation.trace import phase,resource
from s2r_isolation.pins import FRESH as BEFORE
from .guard import HERE,PRIOR,PIN,read,save,require,sha
from .clock import PLAN
from .timing import gate,chain

def inputs(src):
    current=json.loads((src/'环境.json').read_text())
    history=json.loads((PRIOR/'实测/环境.json').read_text())
    require(sha(PRIOR.parent/'SHA256SUMS')==PIN and current['source']==BEFORE==sha(PRIOR/'实测/整场.csv'),'baseline')
    require(sha(HERE/'plan.md')==PLAN==current['plan'] and current['manifest']==history['manifest'],'plan')
    for a,b in zip(current['models'],history['models'],strict=True):
        for k in ('main','aux'):
            require(all(a[k][u]==b[k][u] for u in ('before','after','fused')),'graphs')
        require(all(a[u]==b[u] for u in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max')),'setup')
    require(len(current['models'])==2 and current['code']=={n:sha(Path(__file__).with_name(n+'.py'))
            for n in ('engine','measure','guard')},'configuration')
    old=read(PRIOR/'实测/整场.csv')
    f=observations(2,None)
    ages=[x[5]-(f[n-1][1]-f[n-1][4]) if n else None for n,x in enumerate(f)]
    from s2r_interleave.clock import WARM
    ages[0]=f[0][5]-WARM
    return old,f,ages

def annotate(rows,age,on):
    require([int(x['age_ns']) for x in rows]==age,'exposure age')
    output=[]
    previous=None
    for j,(x,k) in enumerate(zip(rows,chain(rows),strict=True)):
        wait=gate(previous,x,on)
        before=int(x['resume_ns'])
        after=int(x['feature_ns'])
        overlap=max(0,int(previous['feature_ns'])-before) if previous else 0
        output.append(dict(offset=k,gate=int(x['gated']),age_ns=age[j],handoff_ns=wait,
                 decode_ns=int(x['decoded_ns'])-int(x['begin_ns']),overlap_ns=overlap,
                 device_stage_ns=after-before,tail_ns=int(x['finish_ns'])-after))
        previous=x
    return output

def pockets(src):
    old,frames,ages=inputs(src)
    result=[];detail=[]
    for n,(j,on) in enumerate([(2576,0),(2576,1),(7682,1),(7682,0)]):
        rows=read(src/('窗口%d.csv'%n))
        plain=read(src/('窗口%d.csv'%(0 if j==2576 else 3)))
        sequence=frames[j:j+392]
        idx=[(i+4473+j)%5301 for i in range(392)]
        due=[x[5]-sequence[8][5] for x in sequence]
        verify(rows,'overlap',0,idx,due)
        ticks=timeline(frames[:j+392],[int(x['due_latency_ns']) for x in rows],j)
        stats=annotate(rows,ages[j:j+392],on)
        for i,(x,r,y,z) in enumerate(zip(ticks,rows,plain,stats,strict=True)):
            x.update(**z,window=n,enabled=on,measure_seq=idx[i],diff=sum(r[u]!=y[u] for u in FIELDS),
                 crops_changed=int(r['crops']!=y['crops']),history_changes=sum(r[u]!=old[8+j+i][u] for u in FIELDS))
        b=ticks[8:]
        detail.extend(b)
        target=next(i for i,x in enumerate(b) if x['seq']==(2775 if j==2576 else 8069))
        def ms(i,k):return round(b[target+i][k+'_ns']/MS,4)
        result.append(dict(window=n,enabled=on,start=j,count=len(b),late=sum(x['late'] for x in b),
            min_slack=min(x['slack_ns'] for x in b),seq=b[target]['seq'],latency=ms(0,'latency'),slack=ms(0,'slack'),
            next_latency=ms(1,'latency'),next_slack=ms(1,'slack'),handoff=ms(1,'handoff'),after_slack=ms(2,'slack'),
            changes=sum(x['diff'] for x in ticks),crops=sum(x['crops_changed'] for x in ticks),history_changes=sum(x['history_changes'] for x in b)))
    return result,detail

def inspect(src):
    from .pins import FRESH
    require(sha(src/'整场.csv')==FRESH,'changed')
    old,frames,ages=inputs(src)
    new=read(src/'整场.csv')
    due=[k*10**9//15 for k in range(-8,0)]+[f[5]-frames[0][5] for f in frames]
    ids=[(4465+i)%5301 for i in range(len(due))]
    profiles=[]
    for name,rows in [('old',old),('new',new)]:
        summary,ticks=batch(name,'overlap',0,rows,frames,ids,due,old,True)
        stage=annotate(rows,[0]*8+ages,True) if name=='new' else annotate(
            [dict(x,gated=0,resume_ns=x['decoded_ns'],age_ns=a) for x,a in zip(old,[0]*8+ages,strict=True)],[0]*8+ages,False)
        for i,(e,s) in enumerate(zip(ticks,stage[8:],strict=True)):
            e.update(**s,phases_late=len(phase(e['previous_ns'],e['commit_ns'])),transfer_seq=frames[i][7])
        summary.update(resource(summary,read((src if name=='new' else PRIOR/'实测')/'资源.csv')))
        summary.update(gated=sum(x['gate'] for x in ticks),age_triggers=sum(x['offset']==0 for x in ticks),
            lead=sum(x['late'] for x in ticks if x['offset']==0),successor=sum(x['late'] for x in ticks if x['offset']==1),
            second=sum(x['late'] for x in ticks if x['offset']==2),outside=sum(x['late'] for x in ticks if x['offset']==-1))
        profiles.append((summary,ticks))
    require(profiles[0][0]['late']==2 and profiles[0][0]['first_ms']==185340,'prior')
    return profiles

def run(src,dest):
    windows,small=pockets(src)
    summary=inspect(src)
    phases=[];comparisons=[];times=[]
    for report,ticks in summary:
        times.extend(ticks)
        for i in range(20):
            lost=[r for r in ticks if i in phase(r['previous_ns'],r['commit_ns'])]
            phases.append(dict(name=report['name'],ms=i,late=len(lost),first=lost[0]['seq'] if lost else None))
            if not i:require(len(lost)==report['late'],'phase')
    for x,y in zip(summary[0][1],summary[1][1],strict=True):
        require(all(x[k]==y[k] for k in ['seq','transfer_seq','rx_ns','measure_seq','offset','deadline_ns']),'pairing')
        if x['offset']<0 and not x['late'] and not y['late']:continue
        p={k:y[k] for k in ('seq','transfer_seq','measure_seq','offset','gate','age_ns','changes')}
        for r,k in [(x,'old'),(y,'new')]:
            p[k+'_late']=r['late']
            for field in ('slack','latency','handoff','overlap','device_stage','tail'):
                p[k+'_'+field+'_ms']=round(r[field+'_ns']/MS,4)
        comparisons.append(p)
    dest.mkdir()
    for label,rows in [('局部',windows),('窗口',small),('长测',[r for r,_ in summary]),('交接',times),('相位',phases),('相邻',comparisons)]:
        save(dest/(label+'.csv'),rows)
    print([j for j,_ in summary],flush=True)
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
