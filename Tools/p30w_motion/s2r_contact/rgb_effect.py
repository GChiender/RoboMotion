"""Exact telescoping age budget. Counterfactual deductions do not produce decisions."""
from collections import Counter
from pathlib import Path
import sys,json
import numpy as np
from s2r_rgb import fresh
from s2r_rgb.inputs import MS,require,sha,jsonl,write,lines,describe
from s2r_recheck.rgb_live import CLOCK,CURRENT,REF
from s2r_recheck.rgb_live_score import phase_score,stats,slide
from s2r_recheck.rgb_report import csv_write
from .rgb_play import ORDER,check_arrivals


def pieces(prior,conversion,frames,r):
    origin=min(v['raw_estimate_ns'] for v in frames)
    last=max(frames,key=lambda f:f['host_ns'])
    require([slide(r,s) for s in r['due']]==[v['host_ns'] for v in frames],'delivery timestamp')
    out=dict(interval_ns=origin-prior,capture_skew_ns=last['raw_estimate_ns']-origin,
        dequeue_ns=last['dequ'],transit_est_ns=last['host_ns']-last['raw_estimate_ns']-last['dequ'],
        late_ns=max(r['arr'])-max(r['due']),remaining_decode_ns=max(r['end'])-max(r['arr']),
        inference_queue_ns=r['infer']-max(r['end']),first_ns=r['early']-r['infer'],
        tail_ns=r['done']-r['early'],conversion_ns=conversion)
    require(min(out.values())>=0 and sum(out.values())==slide(r,r['done'])-prior+conversion,'inconsistent clock')
    return out


def burden(row,budget,skip=()):
    return max(0,sum(v for key,v in row.items() if key not in skip)-budget)


def elapsed(values):
    v=np.asarray(values)/MS
    return dict(describe(v.tolist()),minimum=float(v.min()),mean=float(v.mean()),sum_s=float(v.sum()/1000))


def cables(cameras):
    pairs,files=fresh.verified()
    rows=[]
    for i,pair in enumerate(pairs):
        for j,v in enumerate(pair):
            f=cameras[2*i+j]
            require(v['sequence']==f['sequence'] and v['board_ns']==f['board_ns'] and
                    v['camera']==f['camera'] and v['host_rx_mono_ns']==f['host_ns'] and
                    v['dequeue_age_ns']==f['dequeue_ns'] and v['segment']==f['segment'] and
                    v['idx']==f['idx'] and f['batch']==i,'clock or image mismatch')
            f['dequ']=v['dequeue_age_ns']
            link=f['host_ns']-f['raw_estimate_ns']-f['dequ']
            require(link>=0,'clock mapping')
            rows.append(dict(camera=v['camera'],idx=v['idx'],segment=v['segment'],sha256=f['sha256'],batch=i,
                        sequence=v['sequence'],board_ns=f['board_ns'],host_ns=f['host_ns'],
                        byte_count=v['length_bytes'],dequeue_ns=f['dequ'],transit_est_ns=link,
                        clock_uncertainty_ns=f['clock_uncertainty_ns'],causal_est_ns=f['raw_estimate_ns']))
    totals={}
    for stream in ['video0','video2']:
        sel=[r for r in rows if r['camera']==stream]
        p=fresh.SOURCE/'同步影像'/stream/'events.jsonl'
        capture=jsonl(p)[0]
        require((capture['fourcc'],capture['fps_num'],capture['fps_den'],capture['width'],capture['height'])
                ==('MJPG',10,1,1280,720),'format')
        require(len(sel)==576 and set(np.diff([a['sequence'] for a in sel]))=={1},'sequence gap')
        totals[stream]=dict(period=elapsed(np.diff([r['board_ns'] for r in sel])),
          dequeue=elapsed([r['dequeue_ns'] for r in sel]),transit_est=elapsed([r['transit_est_ns'] for r in sel]),
          bytes=describe([r['byte_count'] for r in sel]),event_sha=sha(p))
    totals['jpeg_sha_count']=len(set(r['sha256'] for r in rows))
    totals['format_files']=files
    totals['capture_code']={k:sha(fresh.SOURCE/'同步影像/程序'/k) for k in ('board_uvc.py','record_uvc.py')}
    totals['rx_gap']=elapsed([abs(a['host_ns']-b['host_ns']) for a,b in zip(rows[::2],rows[1::2])])
    totals['board_gap']=elapsed([abs(a['board_ns']-b['board_ns']) for a,b in zip(rows[::2],rows[1::2])])
    totals['last_rx']=Counter(max(pair,key=lambda v:v['host_rx_mono_ns'])['camera'] for pair in pairs)
    return totals,rows


def score(folder,tag,raw,ref,truth):
    historical=tag=='prior'
    path=folder.parent/'实速回放01/async.jsonl' if historical else folder/(tag+'.jsonl')
    if historical:require(sha(path)=='7f5e9e2f7fe7d8ef7557c34fa7728699bd0da20c7d51b50c9bc08be221b0f334','prior')
    data=jsonl(path)
    q,s=phase_score('async',path,raw,ref,truth)
    single=[]
    for k,(r,x) in enumerate(zip(data,q,strict=True)):
        if historical:continue
        check_arrivals(r['due'],r['arr'],r['begin'],r['end'],r['infer'],r['first_times'],r['complete'],r['done'])
        require(r['early']==r['first_times'][-1],'stage timestamp')
        alarms=[z for z,v in zip(r['first_times'],r['views']) if v['first']['alarm']]
        if alarms:
            z=min(alarms)
            single.append(dict(tag=tag,batch=k,sequence=x['sequence'],ready_ns=slide(r,z),
                          lead_vs_dual_ns=r['early']-z,lead_vs_full_ns=r['done']-z,
                          confirmed_full=x['full']['alarm'],invalid=','.join(x['first']['invalid'])))
    s['first_alarms']=len(single)
    s['lead_first_view']=None if not single else elapsed([r['lead_vs_dual_ns'] for r in single])
    s['lead_any_alarm']=None if not single else elapsed([r['lead_vs_full_ns'] for r in single])
    s['full_only_alarm']=[r['batch'] for r in q if r['full']['alarm'] and not r['first']['alarm']]
    s['strict_failures']=[r['batch'] for r in q if not r['strict_links']]
    s['by_chair']=None if historical else {str(n):elapsed([r['done']-r['infer'] for r in data if r['seats']==n])
                    for n in sorted({r['seats'] for r in data})}
    parts=[]
    for k,r in enumerate(data[1:],1):
        v=raw[2*k:2*k+2]
        previous=min(f['raw_estimate_ns'] for f in raw[2*k-2:2*k])
        shift=q[k-1]['full']['conversion_ns']
        p=pieces(previous,shift,v,r)
        final=burden(p,250*MS)
        early=burden(p,250*MS,('tail_ns',))
        parts.append(dict(tag=tag,after=k-1,**p,elapsed_beyond_expiry_ns=final,
                     first_beyond_expiry_ns=early,previous_failed=bool(q[k-1]['full']['invalid']),
                     current_failed=bool(q[k]['full']['invalid'])))
    s['parts']={key:elapsed([r[key] for r in parts]) for key in [*p,'elapsed_beyond_expiry_ns','first_beyond_expiry_ns']}
    s['sensitivity']={}
    for label,keys in [('remove_inference',['first_ns','tail_ns']),('remove_host',['late_ns','remaining_decode_ns',
          'inference_queue_ns','first_ns','tail_ns']),('remove_transfer',['transit_est_ns']),
          ('remove_dequeue',['dequeue_ns']),('zero_decode_queue',['late_ns','remaining_decode_ns','inference_queue_ns'])]:
        missing=[burden({k:r[k] for k in p},250*MS,keys) for r in parts]
        s['sensitivity'][label]=dict(intervals_late=sum(x>0 for x in missing),amount=elapsed(missing))
    for mode in ('elapsed_beyond_expiry_ns','first_beyond_expiry_ns'):
        s[mode+'_n']=sum(row[mode]>0 for row in parts)
    return q,s,data,parts,single


def stale(row,nxt):
    start=row['ready_ns']
    require(start<=nxt,'reversal')
    if row['invalid']:return nxt-start
    return max(0,nxt-start+row['age_ns']+row['conversion_ns']-250*MS)


def run(folder):
    src=folder.parent/'交付复核01'
    ref=folder.parent/'实录巡检01/本场检测/frames.jsonl'
    require(sha(src/'current_clocks.jsonl')==CLOCK and sha(src/'current.jsonl')==CURRENT and sha(ref)==REF,'inputs')
    raw=jsonl(src/'current_clocks.jsonl')
    truth=jsonl(ref)
    baseline=jsonl(src/'current.jsonl')
    video,clock=cables(raw)
    tags=('prior',*ORDER)
    runs={tag:score(folder,tag,raw,baseline,truth) for tag in tags}
    start=max(q[0]['full']['ready_ns'] for q,*_ in runs.values())
    last=max(f['host_ns'] for f in raw)
    stats_out={}
    reference=runs[ORDER[0]][2]
    tick_rows=[]; allparts=[]; alarms=[]; results=[]
    for tag in tags:
        queue,summary,data,parts,signals=runs[tag]
        diffs=Counter()
        for k,(row,x) in enumerate(zip(queue,data,strict=True)):
            if tag!='prior':
                for j,v in enumerate(x['views']):
                    for key in ('features_sha256','detail_sha256'):
                        if v[key]!=reference[k]['views'][j][key]:
                            diffs[key]+=1
                            for mode in ['first','full']:
                                row[mode]['invalid'].append('payload')
        summary['detail_diff']=None if tag=='prior' else dict(diffs)
        for stage in ('first','full'):
            seq=[r[stage] for r in queue]
            strict=[dict(r,invalid=r['invalid']+([] if q['strict_links'] else ['triple']))
                    for r,q in zip(seq,queue)]
            u,t=stats(seq,start,last)
            z,e=stats(strict,start,last)
            tick_rows.extend(dict(tag=tag,stage=stage,start=start,stop=last,**f,strict_points=g['fresh_ticks'])
                             for f,g in zip(t,e))
            gaps=[stale(a,b['ready_ns']) for a,b in zip(seq,seq[1:])]
            summary[stage]=dict(valid=sum(not x['invalid'] for x in seq),strict=sum(not x['invalid'] for x in strict),
                 alarm=sum(r['alarm'] for r in seq),unusable_alarm=sum(r['alarm'] and bool(r['invalid']) for r in seq),
                 failures=Counter(reason for x in seq for reason in x['invalid']),
                 age=elapsed([r['age_ns'] for r in seq]),gap=elapsed(gaps),positive=sum(g>0 for g in gaps),
                 ticks=u,strict_ticks=z)
            for p,g in zip(parts,gaps):p[stage+'_stale_ns']=g
        alarms.extend(signals)
        allparts.extend(parts)
        for row in queue:
            results.append(dict(tag=tag,**{k:v for k,v in row.items() if k!='views'}))
        stats_out[tag]=summary
        print(tag,summary['full']['valid'],summary['full']['ticks']['pct'],summary['first']['ticks']['pct'],
              summary['full']['gap'],dict(diffs),flush=True)
    comparisons={}
    for i in (1,2):
        old=runs['original'+str(i)][0]
        fused=runs['fused'+str(i)][0]
        diff={}
        for key in ('service_ns','pair_to_done_ns','first_processing_ns','gpu_queue_ns'):
            change=[a[key]-b[key] for a,b in zip(old,fused)]
            diff[key]=dict(saved=elapsed(change),faster=sum(c>0 for c in change))
        comparisons[i]=diff
    csv_write(folder/'frames.csv',clock)
    csv_write(folder/'intervals.csv',allparts)
    csv_write(folder/'alerts.csv',alarms)
    csv_write(folder/'ticks.csv',tick_rows)
    lines(folder/'validity.jsonl',results)
    report=dict(source=video,start_ns=start,stop_ns=last,order=tags,results=stats_out,comparisons=comparisons,
                script=sha(Path(__file__)),setup=sha(folder/'setup.json'))
    write(folder/'report.json',report)


if __name__=='__main__':run(Path(sys.argv[1]))
