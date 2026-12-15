"""Exercise the real offline dispatch graph with mutually isolated substitutions, then the uncut tape."""
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
import sys,csv,json
from pathlib import Path
from collections import Counter
from s2r_traction.rgb_gate import Gate,STEP
from .rgb_gate import Evidence,snapshot,signal,probe,Dispatch
from .rgb_read import put,write,freeze,digest,jsonl,require,CAMS

def csvrows(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def probe_pair(job):
    group,x,y,row,origin=job
    pair=(x,y)
    require(tuple(v['camera'] for v in pair)==CAMS,'wrong pair')
    alarm=any(int(v['alarm']) for v in pair)
    danger=any(int(v['near']) or int(v['uncertain']) for v in pair)
    flags=[int(v['marker']) for v in pair]
    marker=Evidence(1 in flags,False,2 in flags)
    v10=Evidence(alarm,danger)
    key='pair' if group=='C' else 'seq'
    require(x[key]==y[key],'pair index')
    out=dict(group=group,seq=int(x[key]),marker=int(any(flags)),
             nearest=int(any(int(v['nearest']) for v in pair)),alarm=int(alarm),person=int(danger),
             rear=int(x['alarm']),front=int(y['alarm']))
    if group=='C':
        for k in ['obstacle','occupied']:
            out[k]=int(any(int(v[k]) for v in pair))
        out['clear']=int(all(int(v['clear']) for v in pair))
        timed=v10._replace(valid=False)
    else:
        require(out['seq']==row['seq'] and all(v['sha256']==r['sha256'] for v,r in zip(pair,row['views'],strict=True)),
                'visual source mismatch')
        now=origin+((row['ready_ns']-origin+STEP-1)//STEP)*STEP
        timed=snapshot(row,now)
        require(timed.alarm==alarm and timed.person==danger,'visual flag mismatch')
        out.update(region=row['region'],ready_ns=row['ready_ns'],check_ns=now,
                   age_ns=now-row['stamp_ns']+row['conversion_ns'],window_ok=int(timed.valid))
    # Each counterfactual is a NEW graph. No tape chronology is claimed here.
    cases=dict(marker_only=(marker,None,False,False),v10_only=(v10,None,False,False),
               isolated=(timed,None,False,False),guarded=(timed,None,True,False),
               running=(timed,None,True,True),positive=(timed,True,True,False))
    for name,(ev,proof,strict,running) in cases.items():
        z=probe(signal(ev,proof,strict),running)
        out[name]=z['status']
        require(z['permit']==(ev.valid and not (ev.alarm or ev.person or ev.unknown) and
                              (not strict or proof is True)),name+' unexpected permit')
        if not z['permit']:require('STOP' in z['effects'],'stop effect missing')
    return out

def timeline(dest,rows,faults):
    """No virtual grace, no independent range, no disconnected cuts."""
    t0=rows[0]['ready_ns']
    gate=Gate(rows,'early',faults)
    graph=[];ticks=[];prev=False
    with closing(Dispatch('whole',':memory:')) as d:
        for k,now in enumerate(range(t0,rows[-1]['ready_ns']+STEP,STEP)):
            event=gate.tick(now,False)
            veto=not event['admit']
            if k%10==0 or veto!=prev:
                e=Evidence(event['block'],event['person'],False,not event['invalid'])
                g=d.tick(k*20,True,**signal(e,None))
                graph.append(dict(ms=k*20,status=g['status'],reason=g['reason'],permit=int(g['permit']),
                                  effect=','.join(g['effects'])))
            require(not g['permit'] and not event['admit'],'missing proof permitted')
            ticks.append(dict(ms=k*20,n=len(event['full']),alerts=len(event['alerts']),
                faults=len(event['telemetry']),batch=event['batch'],age_ns=event['age_ns'],
                issues=','.join(event['issues']),permit=int(g['permit']),admit=int(event['admit'])))
            prev=veto
    require(gate.i==len(rows) and gate.j==len(gate.alarms),'lost tail')
    write(dest/'ticks.csv',ticks);write(dest/'graph.csv',graph)
    return dict(steps=len(ticks),graph_calls=len(graph),permits=sum(t['permit'] for t in ticks),
            graph_status=Counter(v['status'] for v in graph),first=graph[0],
            full=sum(t['n'] for t in ticks),early=sum(t['alerts'] for t in ticks),
            no_full=sum(not t['n'] for t in ticks),faults=sum(t['faults'] for t in ticks),
            after=sum(t>now for t,_ in faults))

def run(dest):
    src=dest.parent/'本台图像时序01';freeze(src)
    info=json.loads((dest/'source.json').read_text())
    rows=jsonl(src/'full.jsonl')
    faults=[(int(x['at_ns']),x['kind']) for x in csvrows(src/'faults.csv')]
    results={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for group in ('C','D'):
            p=dest/(group+'.csv')
            require(digest(p)==info[group],'raw readout changed')
            frame=csvrows(p)
            jobs=[(group,a,b,rows[i] if group=='D' else None,rows[0]['ready_ns'])
                  for i,(a,b) in enumerate(zip(frame[::2],frame[1::2],strict=True))]
            probes=list(pool.map(probe_pair,jobs,chunksize=24))
            write(dest/(group+'_probe.csv'),probes)
            results[group]={k:Counter(v[k] for v in probes) for k in
                           ('marker_only','v10_only','isolated','guarded','running','positive')}
            print(group,len(probes),results[group],flush=True)
    results['timeline']=timeline(dest,rows,faults)
    print(results['timeline'],flush=True)
    put(dest/'result.json',results)
if __name__=='__main__':run(Path(sys.argv[1]))
