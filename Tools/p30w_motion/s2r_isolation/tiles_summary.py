"""Summaries. Board bounds stay on the device clock, independently of host receipt."""
from collections import defaultdict
from pathlib import Path
import sys,json
import numpy as np
from s2r_interleave.repeat_sim import rows,write,check
from .tiles_source import LEDGER,B_INDEX,MODES,verify_sources
from .tiles_run import CORE,EXTRA

def board_span(table,frame):
    if any(t>dq for t,dq in table) or any(t>=u for (t,_),(u,_) in zip(table,table[1:])):
        raise ValueError('invalid original timings')
    if frame is None:
        return None,None,0
    if not 3<=frame<=len(table):
        raise ValueError('require a complete triple')
    dq=table[frame-1][1]
    elapsed=dq-table[0][0]
    return elapsed/1e6,(dq-table[1][0])/1e6,int(elapsed<=250_000_000)

def timestamps():
    verify_sources((B_INDEX,LEDGER))
    data={('D_'+r['camera'],int(r['seq'])):(int(r['raw_ns']),int(r['dequeue_ns'])) for r in rows(LEDGER)}
    for line in B_INDEX.read_text().splitlines():
        r=json.loads(line)
        data['B_video2',r['sequence']]=(r['v4l2_mono_ns'],r['board_dequeue_mono_ns'])
    return data

def digest_group(split,section,group,mode,kind,sample):
    found=[r for r in sample if int(r['found'])]
    def total(k):return sum(int(r[k]) for r in sample)
    record=dict(split=split,section=section,stream=group,mode=mode,kind=kind,
           events=len(sample),old=total('old'),detected=len(found),rate=len(found)/len(sample),
           global_only=sum(r['reason']=='1' for r in found),local_only=sum(r['reason']=='2' for r in found),
           both=sum(r['reason']=='3' for r in found),miss=len(sample)-len(found),
           host_by250=total('by250'),board_by250=total('board250'))
    for col in ['frame','raw_ms','host_ms','board_ms','board_from_second_ms']:
        values=[float(r[col]) for r in found]
        for q,name in [(0,'min'),(50,'p50'),(95,'p95'),(100,'max')]:
            record[col+'_'+name]=float(np.percentile(values,q)) if values else None
    return record

def summarize(folder):
    index=timestamps()
    six=rows(folder/'六帧.csv')
    groups=defaultdict(list)
    adverse=[]
    clocks=[]
    pair=defaultdict(dict)
    for r in six:
        first=int(r['first'])
        timing=[index[r['stream'],first+k] for k in range(6)]
        t=board_span(timing,int(r['frame']) if r['frame'] else None)
        r.update(board_ms=t[0],board_from_second_ms=t[1],board250=t[2])
        ids={k:r[k] for k in ['split','stream','section','mode','kind','first','last']}
        clocks.append(dict(**ids,frame=r['frame'],raw_ms=r['raw_ms'],host_ms=r['host_ms'],
                      dq_first_ns=timing[0][1],stamp_first_ns=timing[0][0],
                      dq_detected_ns=timing[int(r['frame'])-1][1] if r['frame'] else None,
                      board_ms=t[0],board_from_second_ms=t[1],board250=t[2]))
        negative=r['kind'] in ('original','live_recode')
        if bool(int(r['found']))==negative:
            adverse.append(dict(**ids,issue='natural_alert' if negative else 'missed_injection',
                            min_median=min(float(r['median_'+str(k)]) for k in range(3,7)),
                            min_local=min(float(r['local_'+str(k)]) for k in range(3,7))))
        part='low' if r['section']=='low' else 'turn'
        for sec,g in [('all','both'),(part,'both'),(part,r['stream'])]:
            if r['split']=='B' and sec=='all':continue
            groups[r['split'],sec,g,r['mode'],r['kind']].append(r)
        pair[r['split'],part,r['kind'],r['stream'],r['section'],first][r['mode']]=r
    overview=[digest_group(*key,value) for key,value in groups.items()]
    compact=[r for r in overview if r['stream']=='both']
    comparisons=[]
    for split,part in [('B','low'),('D','low'),('D','turn'),('D','all')]:
        for kind in CORE+EXTRA:
            sample=[v for (s,p,k,*_),v in pair.items() if split==s and (part=='all' or p==part) and kind==k]
            def n(raw,mini):
                return sum(int(x['raw']['found'])==raw and int(x['mini']['found'])==mini for x in sample)
            comparisons.append(dict(split=split,section=part,kind=kind,n=len(sample),raw_only=n(1,0),
                                    mini_only=n(0,1),both=n(1,1),neither=n(0,0)))
    check(all(x['events'] in (144,226,96,130) if x['kind'] in CORE else
          x['events'] in (36,58,24,34) for x in compact),'counts')
    for name,content in [('汇总',compact),('分摄', [r for r in overview if r['stream']!='both']),
            ('时标',clocks),('配对',comparisons),('反例',adverse)]:
        write(folder/(name+'.csv'),content)
    print('cases',len(six),'exceptions',len(adverse))

if __name__=='__main__':
    summarize(Path(sys.argv[1]))
