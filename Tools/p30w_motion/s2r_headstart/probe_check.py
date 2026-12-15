"""Observe full-pipeline sensitivity. Do not replace the previously measured full run."""
import sys,json
from pathlib import Path
from .proof import sources,check,timeline,FIELDS,pct,annotate
from .order import ORDER
from .source import HERE,read,save,sha,require

def probe(root,dest):
    src=HERE/'实测'
    old,events,frames=sources(src)
    meta=json.loads((root/'环境.json').read_text())
    before=json.loads((src/'环境.json').read_text())
    require(meta['source']==before['source'] and meta['manifest']==before['manifest'] and
       meta['plan']==sha(HERE/'probe.md') and meta['code']=={k:sha(Path(__file__).with_name(k+'.py'))
         for k in ['probe_engine','source','flow','stripe','probe','order']},'probe setup')
    for u,v in zip(meta['models'],before['models'],strict=True):
        require(all(u[k]==v[k] for k in ('gpu','torch','cv','frozen','sizes','transform_min','transform_max')) and
          all(u[k][j]==v[k][j] for k in ('main','aux') for j in ('before','after','fused')),'probe configuration')
    results=[];details=[]
    for n,(j,parts) in enumerate(ORDER):
        rows=read(root/('窗口%d.csv'%n))
        check(rows,old,events,j,1)
        hot={7682:(5,8069),2576:(1,2775),6736:(2,6935)}[j]
        base=read(src/('窗口%d.csv'%hot[0]))
        ticks=timeline(frames[:j+392],[int(x['due_latency_ns']) for x in rows],j)
        for i,(x,y,t) in enumerate(zip(rows,base,ticks,strict=True)):
            require(x['seq']==y['seq'] and int(x['parts'])==parts,'input comparison')
            side='rear' if int(x['rear_due_ns'])>=int(x['front_due_ns']) else 'front'
            t.update(**annotate(x),window=n,stripes=parts,scored=int(i>=8),camera=side,measure_seq=int(x['seq']),
                resize=int(x[side+'_end_ns'])-int(x[side+'_decode_ns']),
                changes=sum(int(x[k]!=y[k]) for k in FIELDS),diff_crop=int(x['crops']!=y['crops']))
        details.extend(ticks)
        focus=next(x for x in ticks if x['seq']==hot[1])
        valid=ticks[8:]
        results.append(dict(window=n,stripes=parts,focus=hot[1],pairs=len(valid),
              late=sum(x['late'] for x in valid),slack=min(x['slack_ns'] for x in valid),
              focus_slack=focus['slack_ns'],focus_resize=focus['resize'],focus_launch=focus['launch'],
              focus_device=focus['device'],focus_tail=focus['tail'],
              changes=sum(x['changes'] for x in ticks),crops=sum(x['diff_crop'] for x in ticks),
              resize50=pct([x['resize'] for x in valid],50),resize95=pct([x['resize'] for x in valid],95),
              p95=pct([x['latency_ns'] for x in valid],95)))
    dest.mkdir()
    save(dest/'补测.csv',results);save(dest/'时间.csv',details)
    print('timing',[(x['window'],x['late'],x['slack'],x['changes'],x['crops']) for x in results])

if __name__=='__main__':probe(*map(Path,sys.argv[1:]))
