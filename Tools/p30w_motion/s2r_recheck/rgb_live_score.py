"""Wall delivery latency and freshness of a frozen V10 run. No control or transport."""
from collections import Counter
from pathlib import Path
import sys,json
from s2r_rgb.inputs import require,MS,sha,jsonl,describe,lines,write
from .rgb_live import validate,CLOCK,CURRENT,REF
from .rgb_delivery import identity
from .rgb_clocks import reasons
from .rgb_report import ticks,csv_write


def slide(r,stamp):
    return stamp-r['base']+r['origin']


def validate_clocks(r,frames):
    require([slide(r,t) for t in r['due']]==[f['host_ns'] for f in frames],'changed arrival')


def stats(seq,start,end):
    by_phase=[dict(phase=i,**ticks(seq,start,end,i)) for i in range(20)]
    totals={k:sum(r[k] for r in by_phase) for k in
            ['ticks','fresh_ticks','prefix_ticks','fresh_plus10','fresh_plus20','age_unknown']}
    return dict(**totals,pct=100*totals['fresh_ticks']/totals['ticks'],
                longest=max(q['longest_fresh'] for q in by_phase),prefix=max(q['prefix_ticks'] for q in by_phase),
                continuous=sum(q['prefix_ticks']==q['ticks'] for q in by_phase)),by_phase


def phase_score(mode,src,cameras,reference,truth):
    raw=jsonl(src)
    require(len(raw)==576 and len(cameras)==1152,'count mismatch')
    require(len({(r['origin'],r['base']) for r in raw})==1,'unstable clock')
    prev=0
    queue=[]
    data={}
    for k,r in enumerate(raw):
        f=cameras[2*k:2*k+2]
        require(k==r['batch'] and r['origin']==min(a['host_ns'] for a in cameras[:2]),'batch')
        validate(mode,*[r[key] for key in ['due','arr','begin','end','infer','early','done']],prev)
        validate_clocks(r,f)
        views=[]
        for j,v in enumerate(r['views']):
            c=f[j];orig=truth[2*k+j];base=reference[k]['views'][j]
            require(c['batch']==k and c['origin_matches'] and identity(c,v) and identity(v,orig)
                    and identity(v,base),'mixed image')
            ok=v['first']==base['first'] and v['full']=={q:orig[q] for q in v['full']}
            require(ok==v['exact'] and base['exact'],'inconsistent source')
            views.append(dict(c,exact=ok,estimate_ns=c['raw_estimate_ns'],imu_age_ns=c['refs']['imu']['age_ns']))
        delta=max(c['clock_uncertainty_ns'] for c in views)
        lower=min(c['estimate_ns'] for c in views)
        links=all(q['status']=='ok' and q['host_ns']<=v['host_ns'] and
                  q['previous_host_gap_ns'] is not None and 0<q['previous_host_gap_ns']<=20*MS
                  and q['previous_board_gap_ns'] is not None and 0<q['previous_board_gap_ns']<=lim*MS
                  for v in views for label,lim in [('imu',10),('state',4),('target',4)] for q in [v['refs'][label]])
        row=dict(batch=k,sequence=f[0]['sequence'],strict_links=links,rx=max(c['host_ns'] for c in views),
                 views=views,skew_ns=abs(f[0]['board_ns']-f[1]['board_ns']))
        for name,when in [('first','early'),('full','done')]:
            ready=slide(r,r[when])
            gap=ready-queue[-1][name]['ready_ns'] if queue else 0
            fail=reasons(views,ready,gap)
            age=ready-lower
            if age<=250*MS<age+delta:fail.append('clock_uncertain')
            if delta>MS:fail.append('clock_unbounded')
            if any(c['refs']['imu']['status']!='ok' for c in views):fail.append('no_current_imu')
            row[name]=dict(ready_ns=ready,gap_ns=gap,age_ns=age,conversion_ns=delta,invalid=fail,
                alarm=any(v[name]['alarm'] for v in r['views']),
                people_risk=any(v[name]['near'] or v[name]['uncertain'] for v in r['views']))
        row['arrival_slip_ns']=[x-y for x,y in zip(r['arr'],r['due'])]
        row['decoder_queue_ns']=[x-y for x,y in zip(r['begin'],r['arr'])]
        row['decode_ns']=[x-y for x,y in zip(r['end'],r['begin'])]
        row.update(gpu_queue_ns=r['infer']-max(r['end']),pair_to_infer_ns=r['infer']-max(r['due']),
                   first_processing_ns=r['early']-r['infer'],service_ns=r['done']-r['infer'],
                   lead_ns=r['done']-r['early'],pair_to_done_ns=r['done']-max(r['due']),
                   rx_age_ns=row['rx']-lower,predecode=min(r['begin'])<max(r['arr']),
                   concurrent=bool(k and min(r['begin'])<prev),
                   overlap_gpu=bool(k and min(r['begin'])<prev and max(r['end'])>raw[k-1]['infer']))
        prev=r['done']
        queue.append(row)
    for key in ['arrival_slip_ns','decoder_queue_ns','decode_ns']:
        data[key[:-3]+'_ms']=describe([x/MS for r in queue for x in r[key]])
    for key in ['gpu_queue_ns','pair_to_infer_ns','first_processing_ns','service_ns','lead_ns','pair_to_done_ns','rx_age_ns']:
        data[key[:-3]+'_ms']=describe([r[key]/MS for r in queue])
    for key in ['predecode','concurrent','overlap_gpu','strict_links']:
        data[key]=sum(r[key] for r in queue)
    data['mismatch']=sum(not v['exact'] for r in queue for v in r['views'])
    data['people_risk_only_full']=[r['batch'] for r in queue if r['full']['people_risk'] and not r['first']['people_risk']]
    data['duration_ms']=(raw[-1]['done']-raw[0]['base'])/MS
    data['sha256']=sha(src)
    return queue,data


def run(root):
    src=root.parent/'交付复核01'
    ref=root.parent/'实录巡检01/本场检测/frames.jsonl'
    require(sha(src/'current_clocks.jsonl')==CLOCK and sha(src/'current.jsonl')==CURRENT and sha(ref)==REF,'reference')
    frames=jsonl(src/'current_clocks.jsonl')
    pred=jsonl(src/'current.jsonl')
    truth=jsonl(ref)
    runs={m:phase_score(m,root/(m+'.jsonl'),frames,pred,truth) for m in ['async','serial']}
    start=max(q[0]['full']['ready_ns'] for q,data in runs.values())
    end=max(r['host_ns'] for r in frames)
    phases=[]
    score={}
    for m,(queue,data) in runs.items():
        for name in ['first','full']:
            rows=[r[name] for r in queue]
            strict=[dict(r,invalid=r['invalid']+([] if q['strict_links'] else ['telemetry']))
                    for q,r in zip(queue,rows)]
            totals,by_phase=stats(rows,start,end)
            strict_totals,strict_phases=stats(strict,start,end)
            phases.extend(dict(mode=m,stage=name,t0=start,t1=end,**item,strict_ticks=s['fresh_ticks'])
                     for item,s in zip(by_phase,strict_phases))
            data[name]=dict(batches=len(rows),valid=sum(not r['invalid'] for r in rows),
                causes=Counter(c for r in rows for c in r['invalid']),strict=sum(not r['invalid'] for r in strict),
                alarm_valid=sum(not r['invalid'] and r['alarm'] for r in rows),
                age_ms=describe([r['age_ns']/MS for r in rows]),gap_ms=describe([r['gap_ns']/MS for r in rows[1:]]),
                points=totals,strict_points=strict_totals)
        lines(root/(m+'_queue.jsonl'),queue)
        score[m]=data
        print(m,json.dumps(data))
    csv_write(root/'ticks.csv',phases)
    write(root/'report.json',dict(score=score,start=start,end=end,code=sha(Path(__file__)),timer='monotonic_ns'))


if __name__=='__main__':run(Path(sys.argv[1]))
