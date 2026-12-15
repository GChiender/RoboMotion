"""Aggregate independently indexed video timestamps without persisting raw clocks or identifiers."""
from bisect import bisect_left
from collections import Counter,defaultdict
import csv,io,json,sys
from math import ceil
if __package__:
    from .media import WORK,ANCHOR,check,bound,read_object
else:
    from media import WORK,ANCHOR,check,bound,read_object

LONG=150_000_000
HALF=50_000_000
MS=1_000_000

def compare(before,row):
    result=Counter()
    if before is None:return result
    result['epoch_switch']=int(row['epoch']!=before['epoch'])
    result['boot_switch']=int(row['boot_id']!=before['boot_id'])
    if result['boot_switch'] or result['epoch_switch']:
        result['split']=1
        return result
    seq=row['sequence']-before['sequence']
    if before['sequence']==(1<<32)-1 and row['sequence']==0:
        seq=1
        result['wrap']=1
    result['duplicate']=int(seq==0)
    result['reversed_seq']=int(seq<0)
    result['missing']=max(0,seq-1)
    result['jump']=int(seq>1)
    gap=row['board_unix_ns']-before['board_unix_ns']
    result['reversed_clock']=int(gap<=0 or row['v4l2_mono_ns']<=before['v4l2_mono_ns'])
    result['reversed_host']=int(row['host_rx_mono_ns']<=before['host_rx_mono_ns'])
    result['long_gap']=int(gap>LONG)
    result['spacing_only']=int(gap>LONG and seq==1)
    return result

def align(left,right,limit):
    """Mutual nearest exposure timestamps, with ties to the earlier frame."""
    def nearest(a,x):
        i=bisect_left(a,x)
        if i and (i==len(a) or x-a[i-1]<=a[i]-x):i-=1
        return i
    if not left or not right:return []
    result=[]
    for i,t in enumerate(left):
        y=right[nearest(right,t)]
        if abs(t-y)<=limit and nearest(left,y)==i:result.append((t,y))
    return result

def span(pairs,limit):
    """Duration of the longest paired sequence without a long step in either stream."""
    if not pairs:return 0
    start=prev=pairs[0]
    best=0
    for v in pairs[1:]:
        if not all(0<a-b<=limit for a,b in zip(v,prev)):start=v
        best=max(best,min(a-b for a,b in zip(v,start)))
        prev=v
    return best

DECODE=['data_bytes','time_bytes','frames','ok','empty','bounds','markers','decode','offset_error','flag_disagree','tail_bytes']
COUNTS=DECODE+['empty_tail','clock_identity_error','metadata_error','epoch_switch','boot_switch','split','wrap',
        'missing','jump','duplicate','reversed_seq','reversed_clock','reversed_host','long_gap','spacing_only']

def percentile(a,n):
    return sorted(a)[ceil(len(a)*n/100)-1] if a else None

def ms(x):
    return round(x/MS,6) if x is not None else None

def decoded():
    result={}
    for number in (0,1):
        with (WORK/f'check{number}.jsonl').open() as log:
            for line in log:
                r=json.loads(line)
                key=r['sid'],r['camera'],r['segment']
                check(key not in result,'duplicate segment')
                result[key]=r
    return result

def dual(samples,run_ids):
    rows=[]
    for (sid,boot),cameras in sorted(samples.items()):
        left,right=[sorted(cameras[key]) for key in ('video0','video2')]
        matches=align(left,right,HALF)
        runs=defaultdict(list)
        for x,y in matches:
            runs[run_ids[sid,boot,'video0',x],run_ids[sid,boot,'video2',y]].append((x,y))
        diffs=[abs(x-y) for x,y in matches]
        rows.append(dict(sid=sid,board_epoch=boot,video0=len(left),video2=len(right),paired=len(matches),
                unused0=len(left)-len(matches),unused2=len(right)-len(matches),
                within10ms=sum(t<=10*MS for t in diffs),within25ms=sum(t<=25*MS for t in diffs),
                p50_abs_ms=ms(percentile(diffs,50)),p95_abs_ms=ms(percentile(diffs,95)),
                max_abs_ms=ms(max(diffs,default=None)),
                longest_run_s=round(max((span(v,LONG) for v in runs.values()),default=0)/1e9,6)))
    return rows

def aggregate():
    pairs=bound()
    results=decoded()
    check(set(results)=={k for k,_ in pairs},'decode incomplete')
    before={}
    prefix={}
    group_summary=defaultdict(Counter)
    camera_summary=defaultdict(Counter)
    sessions=defaultdict(set)
    intervals=defaultdict(list)
    uncertainty=defaultdict(list)
    samples=defaultdict(lambda:defaultdict(list))
    run_ids={}
    blocks=defaultdict(list)
    row_tags=defaultdict(set)
    prior_segment={}
    details=[];events=[];runs=Counter()
    for key,members in pairs:
        sid,cam,idx=key
        group=(sid,cam)
        p=prior_segment.get(group,0)
        check(p+1==idx,'segment sequence')
        prior_segment[group]=idx
        source=results[key]
        raw=read_object(members['jsonl'])
        data=raw.splitlines()
        check(len(data)==source['frames'] and source['data_bytes']==members['mjpg']['bytes']
             and source['time_bytes']==members['jsonl']['bytes'],'timestamps changed')
        check(sum(source[k] for k in ('ok','empty','bounds','markers','decode'))==len(data),'decode counts')
        exceptions=dict(source['exceptions'])
        row_counts=Counter({k:source[k] for k in DECODE})
        max_gap=0;max_error=0;cursor=0;epochs=set();ending_empty=0
        blank=broken=0
        for line,entry in enumerate(data,1):
            row=json.loads(entry)
            check(row['boot_id'] and all(type(row[k])==int for k in ['sequence','epoch','offset_bytes','length_bytes',
                'v4l2_mono_ns','board_unix_ns','clock_offset_ns','clock_uncertainty_ns','host_rx_mono_ns']),'types')
            board=prefix.setdefault(row['boot_id'],'G'+str(len(prefix)+1))
            epochs.add(board)
            sessions[sid].add(board)
            earlier=before.get(group)
            metrics=compare(earlier,row)
            if earlier is None or metrics['split']:runs[group]+=1
            stamp=row['board_unix_ns']
            elapsed=None
            if earlier and not metrics['split']:
                elapsed=stamp-earlier['board_unix_ns']
                intervals[group].append(elapsed)
                max_gap=max(max_gap,elapsed)
            metrics['clock_identity_error']=int(row['v4l2_mono_ns']+row['clock_offset_ns']!=stamp)
            metrics['metadata_error']=int(row['clock_uncertainty_ns']<0 or row['sequence']<0 or stamp<=0)
            code=exceptions.get(line,'ok')
            blank+=row['length_bytes']==0
            broken+=cursor!=row['offset_bytes']
            cursor=row['offset_bytes']+row['length_bytes']
            ending_empty=ending_empty+1 if not row['length_bytes'] else 0
            uncertainty[group].append(row['clock_uncertainty_ns'])
            max_error=max(max_error,row['clock_uncertainty_ns'])
            if code=='ok' and not metrics['clock_identity_error'] and not metrics['metadata_error']:
                samples[sid,board][cam].append(stamp)
                run_ids[sid,board,cam,stamp]=runs[group]
            if any(metrics.values()) or line in exceptions:
                events.append(dict(sid=sid,camera=cam,segment=idx,line=line,board_epoch=board,camera_run=runs[group],
                        event='|'.join(k for k in sorted(metrics) if metrics[k] and k not in ('split','missing','spacing_only')) or 'image',
                        missing=metrics['missing'],board_step_ms=ms(elapsed),image=code))
            row_counts.update(metrics)
            blocks[sid,cam,board,runs[group]].append(stamp)
            row_tags[sid,cam,board,runs[group]].add(source['shapes'])
            before[group]=row
        check(cursor+source['tail_bytes']==source['data_bytes'] and blank==source['empty']
              and broken==source['offset_error'],'index review')
        row_counts['empty_tail']=ending_empty
        row_counts['segments']=1
        details.append(dict(sid=sid,camera=cam,segment=idx,board_epochs='|'.join(sorted(epochs)),
            jpeg_thumb=source['shapes'],**{k:row_counts[k] for k in COUNTS},
            max_step_ms=ms(max_gap),max_clock_uncertainty_ns=max_error))
        camera_summary[group].update(row_counts)
        group_summary[sid].update(row_counts)
    axis=[]
    for g,stats in sorted(camera_summary.items()):
        gaps=intervals[g]
        axis.append(dict(sid=g[0],camera=g[1],segments=stats['segments'],runs=runs[g],
                  **{k:stats[k] for k in COUNTS},p50_step_ms=ms(percentile(gaps,50)),p95_step_ms=ms(percentile(gaps,95)),
                  max_step_ms=ms(max(gaps)),max_clock_uncertainty_ns=max(uncertainty[g])))
    scopes=[]
    for sid in 'ABCDEFG':
        stats=group_summary[sid]
        scopes.append(dict(sid=sid,coverage='dual' if stats else 'no_video',epochs='|'.join(sorted(sessions[sid])),
                 segments=stats['segments'],**{k:stats[k] if stats else None for k in COUNTS}))
    epochs=[]
    for key,stamps in sorted(blocks.items()):
        sid,cam,boot,num=key
        gaps=[y-x for x,y in zip(stamps,stamps[1:])]
        epochs.append(dict(sid=sid,camera=cam,board_epoch=boot,camera_run=num,frames=len(stamps),
            segment_thumbs='|'.join(sorted(row_tags[key])),span_s=round((stamps[-1]-stamps[0])/1e9,6),
            median_step_ms=ms(percentile(gaps,50)),max_step_ms=ms(max(gaps,default=None))))
    return {'分片复核':details,'序列与时钟异常':events,'相机汇总':axis,'场次汇总':scopes,'双摄配对':dual(samples,run_ids),'时钟分段':epochs}

def run(action):
    check(action in ('make','verify'),'mode')
    out=WORK/'正式'
    reports=aggregate()
    if action=='make':out.mkdir(exist_ok=True)
    for title,rows in reports.items():
        buf=io.StringIO()
        w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
        raw=buf.getvalue().encode()
        f=out/(title+'.csv')
        if action=='make':
            with f.open('xb') as dest:dest.write(raw)
        check(f.read_bytes()==raw,'results changed')
        print(title,len(rows))
    grand=Counter()
    for r in reports['分片复核']:
        grand.update({k:r[k] for k in COUNTS})
    print(dict(grand))
    print('manifest',ANCHOR)

if __name__=='__main__':
    run(sys.argv[1])
