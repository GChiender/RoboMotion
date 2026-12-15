"""Read only archived P30W video timing and predictions. No inference, transport, or commands."""
import gzip, hashlib, json, math, sqlite3, sys
from contextlib import closing
from pathlib import Path
from collections import Counter
import numpy as np

MS=1_000_000
CAM=('video0','video2')
BASE=(Path.home() / 'Workspace/RoboDog/实验')
OLD=BASE/'P30W_运动采集/步控_20261212T022002_376950376Z'
LIVE_RECORD=BASE/'P30W_运动采集/手动双向三圈_20261212T100859Z'
V10=BASE/'P30W双RGB_20261211/v10'
PRED='770a5280a47728896a92acd5faa66914a4d067e015c7a9a8ad3892246bdf2b38'
BENCH='1f8fe009b0155ada41369f4e52b8e0ac8c6f3b7a79da1be822cde4eff60a24b7'
GT='0142aef1ada102ab6489a3aafd05078a501bf319ee56e09e9025df46859cadd8'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test, reason):
    if not test:raise ValueError(reason)


def jsonl(path):
    with (gzip.open(path,'rt') if path.suffix=='.gz' else path.open()) as f:
        return [json.loads(line) for line in f]


def write(path,obj):
    with path.open('x') as f:json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False)


def lines(path,rows):
    with path.open('x') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False,separators=(',',':'))+'\n')


def describe(values):
    if not values:return None
    return dict(n=len(values),p50=float(np.median(values)),p95=float(np.percentile(values,95)),
                  worst=float(np.max(values)))


def queue(rx,end,service_ms):
    require(math.isfinite(service_ms) and service_ms>0,'bad service time')
    return max(rx,end)+math.ceil(service_ms*MS)


def origin(history,board,received,dequeued_for):
    """Map board clock to host via fastest recent IMU. Absolute one-way transfer is unknown."""
    offsets=[host-t for t,host in history if 0<=board-t<=2_000*MS and host<=received]
    if not offsets:return None
    # Arrival after dequeue is a hard constraint even if the IMU is heavily delayed.
    return min(board+min(offsets),received-dequeued_for)


def valid(row):
    return bool(row['pair'] and row['ref'] and type(row['sync_ns']) is int and 0<=row['sync_ns']<=10*MS
          and type(row['age_ns']) is int and 0<=row['age_ns']<=250*MS and 0<=row['gap_ms']<=250)


def judge(row):
    if not valid(row):return 'invalid'
    if row['near']:return 'near'
    if row['uncertain']:return 'uncertain'
    if row['obstacle']:return 'obstacle'
    if row['retained'] or row['alarm']:return 'other_alarm'
    return 'no_alarm'


def safe(verdict,independent_clearance):
    # Only one required input to the graph. No implicit depth, pose or motion approval.
    return verdict=='no_alarm' and independent_clearance is True


def old_batches(pairfile):
    src=V10/'predictions.jsonl.gz'
    bench=V10/'bench_V10_cpu_full.json'
    require(sha(src)==PRED and sha(bench)==BENCH,'old source mismatch')
    predictions=jsonl(src)
    batches=jsonl(pairfile)
    n=0
    for i,(r,cost) in enumerate(zip(batches,json.loads(bench.read_text())['rows'],strict=True)):
        require(r['batch']==i and cost['ms']==r['compute_ms'],'timing row changed')
        require(r['paired']==(len(r['frames'])==2),'inconsistent pair')
        r['decode_ms']=0.
        for f,key in zip(r['frames'],cost['keys'],strict=True):
            p=predictions[n];n+=1
            for k in ['camera','segment','idx','sequence','sha256']:
                require(p[k]==f[k],'mismatched RGB')
            require(key==[f[k] for k in ('camera','segment','idx')],'timing source key')
            a=p['V10']
            f.update(kind=a['kind'],alarm=a['alarm'],alarm_reasons=a['alarm_reasons'],
                     retained=a['retained_alert'],occupancy=[q['status'] for q in a['occupancy']])
    require(n==len(predictions)==4222 and len(batches)==2112,'missing old data')
    return batches


def recent_batches(folder):
    src=folder/'frames.jsonl'
    require(sha(src)==json.loads((folder/'run.json').read_text())['result_sha256'],'new source mismatch')
    records=jsonl(src)
    require(len(records)==1152,'short fresh session')
    result=[]
    for i in range(0,len(records),2):
        group=records[i:i+2]
        for f in group:
            f['host_ns']=f['host_rx_mono_ns']
            f['retained']=False
            require(f['sequence']==4473+i//2,'sequence changed')
        require(group[0]['pair_ms']==group[1]['pair_ms'] and group[0]['decode_ms']==group[1]['decode_ms'],'cost')
        result.append(dict(batch=i//2,frames=group,paired=True,boot=0,compute_ms=group[0]['pair_ms'],
                 decode_ms=group[0]['decode_ms'],host_ns=max(f['host_ns'] for f in group),
                 board_ns=max(f['board_ns'] for f in group)))
    return result


def enrich(batches,session):
    db=session/'同步影像/时间对齐/逐帧IMU.sqlite3'
    with closing(sqlite3.connect(db.as_uri()+'?mode=ro&immutable=1',uri=True)) as con:
        transports=con.execute('select transport,min(board_unix_ns),max(board_unix_ns),count(distinct boot_id)'
                               ' from frames group by transport order by min(board_unix_ns)').fetchall()
        require(len(transports)==1+max(r['boot'] for r in batches),'unknown transport')
        last={}
        for row in batches:
            frames=row['frames']
            require(set(f['camera'] for f in frames)<=set(CAM) and
                    (not row['paired'] or sorted(f['camera'] for f in frames)==list(CAM)),'bad views')
            require(row['host_ns']==max(f['host_ns'] for f in frames),'bad rx')
            transport,lo,hi,boots=transports[row['boot']]
            for f in frames:
                board=f['board_ns']
                require(boots==1 and lo<=board<=hi and f['dequeue_age_ns']>=0,'clock mix')
                k=(row['boot'],f['camera'])
                if k in last:
                    require(all(last[k][n]<f[n] for n in ('board_ns','host_ns','sequence')),'noncausal input')
                last[k]=f
                cur=con.execute('select send_ns,host_rx_mono_ns from imu where transport=? and send_ns between ? and ?'
                     ' and host_rx_mono_ns<=? and frozen=0 order by send_ns',
                     (transport,board-2_000*MS,board,f['host_ns']))
                history=cur.fetchall()
                est=origin(history,board,f['host_ns'],f['dequeue_age_ns'])
                f['estimate_ns']=est
                f['imu_age_ns']=board-history[-1][0] if history else None
    return batches


def view(f):
    occ=f['occupancy']
    require(set(occ)<={'uncertain','outside_near_lane','near_in_lane'} and type(f['alarm']) is bool,'unknown policy')
    return dict(camera=f['camera'],segment=f['segment'],idx=f['idx'],sequence=f['sequence'],
                alarm=f['alarm'],near=occ.count('near_in_lane'),uncertain=occ.count('uncertain'),
                obstacle=f['kind']=='obstacle' or 'obstacle' in f['alarm_reasons'],retained=f['retained'],
                sha256=f['sha256'],board_ns=f['board_ns'],imu_age_ns=f['imu_age_ns'],
                estimate_ns=f['estimate_ns'],host_ns=f['host_ns'],dequeue_ns=f['dequeue_age_ns'])


def simulate(batches,extra_ms=0.):
    rows=[]
    prev=None
    part=-1
    end=0
    for b in batches:
        frames=[view(f) for f in b['frames']]
        views={f['camera']:f for f in frames}
        require(len(views)==len(frames),'duplicate view')
        new=not prev or prev['boot']!=b['boot']
        if new:end=0
        seq={f['camera']:f['sequence'] for f in frames}
        if new or seq.keys()!=prev['seq'].keys() or any(seq[k]!=prev['seq'][k]+1 for k in seq) or (
            b['board_ns']-prev['board_ns']>150*MS):part+=1
        start=max(b['host_ns'],end)
        end=queue(b['host_ns'],end,b['compute_ms']+b['decode_ms'])
        t=[f['estimate_ns'] for f in frames]
        board=[f['board_ns'] for f in frames]
        ref=all(x is not None for x in t)
        p=dict(batch=b['batch'],boot=b['boot'],window=part,seq=seq,pair=b['paired'],views=views,
               board_ns=b['board_ns'],sync_ns=max(board)-min(board) if b['paired'] else None,
               alarm=any(f['alarm'] for f in frames),near=sum(f['near'] for f in frames),
               uncertain=sum(f['uncertain'] for f in frames),retained=any(f['retained'] for f in frames),
               obstacle=any(f['obstacle'] for f in frames),rx_ns=b['host_ns'],ready_ns=end,
               compute_ms=b['compute_ms'],decode_ms=b['decode_ms'],wait_ms=(start-b['host_ns'])/MS,
               age_ns=end-min(t)+int(extra_ms*MS) if ref else None,
               ref=ref and all(f['imu_age_ns']<=10*MS for f in frames),
               gap_ms=0 if not prev or prev['window']!=part else (end-prev['ready_ns'])/MS)
        p['verdict']=judge(p)
        rows.append(p)
        prev=p
    return rows


def summarize(rows):
    pairs=[r for r in rows if r['pair']]
    f=[v for r in rows for v in r['views'].values()]
    return dict(frames=len(f),batches=len(rows),paired=len(pairs),windows=len({r['window'] for r in rows}),
          unpaired=len(rows)-len(pairs),no_reference=sum(not r['ref'] for r in pairs),
          age_unknown=sum(r['age_ns'] is None for r in pairs),sync_over_10=sum(r['sync_ns']>10*MS for r in pairs),
          over_250=sum(r['age_ns'] is not None and r['age_ns']>250*MS for r in pairs),
          alarm_pairs=sum(r['alarm'] for r in pairs),rear_obstacle=sum(v['camera']=='video0' and v['obstacle'] for v in f),
          front_obstacle=sum(v['camera']=='video2' and v['obstacle'] for v in f),
          near_pairs=sum(r['near']>0 for r in pairs),uncertain_pairs=sum(r['uncertain']>0 for r in pairs),
          verdicts=Counter(r['verdict'] for r in rows),
          dequeue_ms=describe([v['dequeue_ns']/MS for v in f]),
          rx_from_early_ms=describe([(r['rx_ns']-(r['ready_ns']-r['age_ns']))/MS for r in pairs if r['age_ns'] is not None]),
          compute_ms=describe([r['compute_ms'] for r in pairs]),decode_ms=describe([r['decode_ms'] for r in pairs]),
          wait_ms=describe([r['wait_ms'] for r in pairs]),age_ms=describe([r['age_ns']/MS for r in pairs if r['age_ns'] is not None]),
          sensitivity_not_stale={str(k):sum(r['ref'] and r['age_ns']+k*MS<=250*MS for r in pairs) for k in (0,10,20,40)})


def run(folder,record):
    if record=='old':
        source=folder/'旧场时钟/pairs.jsonl'
        batches=enrich(old_batches(source),OLD)
    elif record=='current':
        source=folder/'本场检测/frames.jsonl'
        batches=enrich(recent_batches(source.parent),LIVE_RECORD)
    else:raise ValueError('unknown source')
    result=simulate(batches)
    out=folder/('时序_'+record)
    out.mkdir()
    target=out/'timeline.jsonl'
    lines(target,result)
    card=dict(source=record,source_sha256=sha(source),script=sha(Path(__file__)),timeline_sha256=sha(target),
              metrics=summarize(result))
    write(out/'timing.json',card)
    print(json.dumps(card['metrics'],indent=1))


if __name__=='__main__':run(Path(sys.argv[1]),sys.argv[2])
