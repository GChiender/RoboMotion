"""Audit every recorded grid against its per-phase and per-event aggregates."""
from .timing_source import (VIS,PLAN,Path,read,read_verified,truth,files,offline,require,
                            np,f,json,table,dump)
from .timing_run import score as base_score
from .timing_explore import score as exploratory_score, MODES


def check(root):
    locked=json.loads((root/'冻结.json').read_text())
    extra=json.loads((root/'探索.json').read_text())
    require(locked['files']==files(),'base fingerprint')
    for name,h in extra['files'].items():
        path=(PLAN.parent if name.endswith('.md') else Path(__file__).parent)/name
        require(h==f.digest(path),'extra fingerprint')
    rows=[]
    for batch in ('D1','D2'):
        now,ref,intent,events=truth(read_verified(batch))
        for group in ('','探索'):
            source=root/batch/group
            summary=read(source/'汇总.csv')
            actual=[]
            with np.load(source/'各拍.npz',allow_pickle=False) as raw:
                for key,values in [('host',now),('reference',ref),('intention',intent)]:
                    np.testing.assert_array_equal(raw[key],values)
                for r in summary:
                    case=r['case'];method=r['method']
                    if group:
                        mat=raw[method+'_'+case]
                        require(mat.shape==(len(now),2),'exploratory shape')
                        require(not ((mat[:,1]==1)&(mat[:,0]!=0)).any(),'invalid event')
                        counts,latencies=exploratory_score(case,method,mat,now,ref,intent,events)
                    else:
                        mat=raw[case]
                        require(mat.shape==(len(now),7),'base shape')
                        require(not ((mat[:,6]==1)&(mat[:,5]!=1)).any(),'invalid event')
                        tally=[];latencies=[]
                        for phase in range(20):
                            i=slice(phase,None,20)
                            s,l=base_score(now[i],ref[i],intent[i],events,mat[i],phase)
                            tally+= [x for x in s if x['method']==method]
                            latencies+= [x for x in l if x['method']==method]
                        counts={k:sum(x[k] for x in tally) for k in tally[0] if k not in ('method','phase')}
                    actual.extend((case,method,int(x['anchor']),int(x['phase']),str(x['delay_ms'] or '')) for x in latencies)
                    for z in ('ticks','supported','false','unknown','yaw_cmd','pulses','matched','misses','unmatched'):
                        require(counts[z]==int(r[z]),'counts')
            text=read(source/'事件.csv')
            require(sorted(actual)==sorted((r['case'],r['method'],int(r['anchor']),int(r['phase']),r['delay_ms'])
                                            for r in text),'latencies')
            for method in sorted({x['method'] for x in summary}):
                cut=13 if batch=='D1' else 25
                cases=[r['case'] for r in summary if r['method']==method][1:cut]
                indexes=[x for x in text if x['method']==method and x['case'] in cases
                         and x['anchor']==x['case'].rsplit('_',1)[1]]
                delays=[float(x['delay_ms']) for x in indexes if x['delay_ms']]
                selected=[r for r in summary if r['method']==method and r['case'] in cases]
                rows.append(dict(batch=batch,method=method,opportunities=len(indexes),
                         found=len(delays),missed=len(indexes)-len(delays),
                         unmatched=sum(int(r['unmatched']) for r in selected),
                         false_ticks=sum(int(r['false']) for r in selected),
                         median_ms=float(np.median(delays)) if delays else None,
                         p95_ms=float(np.percentile(delays,95)) if delays else None))
    return rows


if __name__=='__main__':
    offline()
    root=VIS/'双向预测01'
    result=check(root)
    output=root/'故障目标.csv'
    if not output.exists():
        table(output,result)
        dump(root/'复核.json',{'script_sha256':f.digest(Path(__file__))})
    else:
        require(f.digest(Path(__file__))==json.loads((root/'复核.json').read_text())['script_sha256'],'audit changed')
        require(read(output)==[{k:'' if v is None else str(v) for k,v in r.items()} for r in result],'target summary')
    print('verified',len(result))
