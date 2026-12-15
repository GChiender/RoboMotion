"""Check transport projections and controller timestamps independently of throughput."""
from pathlib import Path
import sys,json
from s2r_isolation.score import timeline,verify,batch,observations,FIELDS,MS,pct
from s2r_isolation.trace import phase,resource
from s2r_split.pins import FRESH as BEFORE
from .source import inputs,block,WINDOWS,HERE,PRIOR,PIN,read,save,require,sha
from .integrity import valid

def sources(src):
    a=json.loads((src/'环境.json').read_text())
    b=json.loads((PRIOR/'实测/环境.json').read_text())
    require(a['plan']==sha(HERE/'plan.md') and a['source']==BEFORE and a['manifest']==b['manifest'],'plan')
    require(a['code']=={k:sha(Path(__file__).with_name(k+'.py')) for k in ('engine','source','flow','measure')},'measurement')
    for x,y in zip(a['models'],b['models'],strict=True):
        require(all(x[k]==y[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max')) and
            all(x[k][j]==y[k][j] for k in ('main','aux') for j in ('before','after','fused')),'graphs')
    old,events=inputs()
    return old,events,observations(2,None)

def check(rows,old,events,j,on):
    base,dues,pairs=block(old,events,j,on)
    ids=[int(x['seq']) for x in base]
    verify(rows,'overlap',0,ids,dues)
    prev=None
    for x,pair in zip(rows,pairs,strict=True):
        require(int(x['early'])==on and valid(x,pair,prev),'early dispatch')
        prev=int(x['feature_ns'])
    return ids,dues

def annotate(x):
    t=lambda key:int(x[key+'_ns'])
    both=max(t('front_due'),t('rear_due'))
    first=min(t('front_due'),t('rear_due'))
    return dict(adjustment=both-t('due'),lead=both-first,started=int(min(t('front_start'),t('rear_start'))<both),
        prepared=int(min(t('front_end'),t('rear_end'))<=both),launch=t('resume')-both,submit=t('submit')-both,
        handoff=t('resume')-t('decoded'),device=t('feature')-t('resume'),tail=t('finish')-t('feature'),
        after_join=t('finish')-both)

def local(src,partial=False):
    old,events,frames=sources(src)
    summary=[];detail=[]
    for n,(j,on) in enumerate(WINDOWS):
        file=src/('窗口%d.csv'%n)
        if partial and not file.is_file():break
        rows=read(file)
        check(rows,old,events,j,on)
        plain=read(src/('窗口%d.csv'%(n if not on else n-1 if n!=2 else 3))) if n!=2 or (src/'窗口3.csv').exists() else None
        if plain is None:
            if partial:break
            raise ValueError('missing control')
        ticks=timeline(frames[:j+392],[int(x['due_latency_ns']) for x in rows],j)
        for i,(a,b,c) in enumerate(zip(ticks,rows,plain,strict=True)):
            a.update(**annotate(b),window=n,early=on,measure_seq=int(b['seq']),changes=sum(b[k]!=c[k] for k in FIELDS),
              crops=int(b['crops']!=c['crops']),history_changes=sum(b[k]!=old[8+j+i][k] for k in FIELDS))
        hot=ticks[8:]
        detail.extend(hot)
        total=lambda key:sum(x[key] for x in hot)
        target=next(x for x in hot if x['seq']==[2775,6935,8069][n//2])
        after=hot[hot.index(target)+1]
        summary.append(dict(window=n,early=on,start=j,pairs=len(hot),late=total('late'),slack=min(x['slack_ns'] for x in hot),
           started=total('started'),prepared=total('prepared'),seq=target['seq'],first=target['slack_ns'],second=after['slack_ns'],
           changes=sum(x['changes'] for x in ticks),crops=sum(x['crops'] for x in ticks),history_changes=total('history_changes'),
           p95=pct([x['latency_ns'] for x in hot],95)))
    return summary,detail

def inspect(src):
    from .pins import FRESH
    require(sha(src/'整场.csv')==FRESH,'changed run')
    old,events,frames=sources(src)
    rows=read(src/'整场.csv')
    ids,due=check(rows,old,events,-8,1)
    results=[]
    parent=read(PRIOR/'处理/交接.csv')[8074:]
    for name,data,folder in [('old',old,PRIOR/'实测'),('new',rows,src)]:
        metrics,ticks=batch(name,'overlap',0,data,frames,ids,due,old,True)
        metrics.update(resource(metrics,read(folder/'资源.csv')))
        for i,(x,row,pre) in enumerate(zip(ticks,data[8:],parent,strict=True)):
            require(int(pre['seq'])==x['seq'] and int(pre['rx_ns'])==x['rx_ns'],'binding')
            if name=='old':
                require(int(pre['commit_ns'])==x['commit_ns'],'prior replay')
                fields=dict(adjustment=0,lead=0,started=0,prepared=0,launch=int(row['resume_ns'])-int(row['due_ns']),
                     submit=int(row['submit_ns'])-int(row['due_ns']),handoff=int(pre['handoff_ns']),
                     device=int(pre['device_stage_ns']),tail=int(pre['tail_ns']),after_join=x['latency_ns'])
            else:fields=annotate(row)
            require(fields['adjustment']+fields['launch']+fields['device']+fields['tail']==x['latency_ns'],'stages')
            x.update(**fields,transfer_seq=frames[i][7],phases_late=len(phase(x['previous_ns'],x['commit_ns'])))
        metrics.update(**{k:sum(x[k] for x in ticks) for k in ('started','prepared','phases_late')},
            sensitive=sum(x['phases_late']>0 for x in ticks),delayed=sum(x['adjustment']>0 for x in ticks),
            h95=pct([x['handoff'] for x in ticks],95))
        results.append((metrics,ticks))
    require(results[0][0]['late']==3 and results[0][0]['first_ms']==185400 and
        results[1][0]['delayed']==1111,'clock reconstruction')
    return results

def run(src,dest):
    windows,cases=local(src)
    scores=inspect(src)
    phases=[];diff=[];paired=[]
    for name,rows in scores:
        for i in range(20):
            late=[x['seq'] for x in rows if i in phase(x['previous_ns'],x['commit_ns'])]
            phases.append(dict(name=name['name'],ms=i,late=len(late),first=late[0] if late else None))
    for a,b in zip(scores[0][1],scores[1][1],strict=True):
        r=dict(seq=a['seq'],measure_seq=a['measure_seq'],transfer_seq=a['transfer_seq'],
            old_late=a['late'],late=b['late'],old_slack=a['slack_ns'],slack=b['slack_ns'],
            shift=b['commit_ns']-a['commit_ns'],early=b['started'],prepared=b['prepared'],
            changed=b['changes'],after_join=b['after_join'],delay=b['adjustment'],
            old_phases=a['phases_late'],phases=b['phases_late'])
        paired.append(r)
        if r['old_phases'] or r['phases'] or r['changed']:diff.append(r)
    dest.mkdir()
    for k,v in [('窗口',cases),('短测',windows),('长测',[x for x,_ in scores]),('交接',scores[0][1]+scores[1][1]),
            ('逐对',paired),('敏感',diff),('相位',phases)]:save(dest/(k+'.csv'),v)
    print(scores[1][0])
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
