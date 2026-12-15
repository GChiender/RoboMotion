"""Retrospective UVC delivery audit only. Never supplies next-frame information to the policy."""
from pathlib import Path
import sys,json
from .inputs import LIVE_RECORD,CAM,MS,jsonl,require,sha,write,describe
from .budget import fetch


def intervals(curr,later):
    for f in [curr,later]:
        require(f['v4l2_flags']==73729 and f['board_dequeue_mono_ns']>=f['v4l2_mono_ns'],'bad UVC stamp')
    dt=later['v4l2_mono_ns']-curr['v4l2_mono_ns']
    require(curr['sequence']+1==later['sequence'] and curr['boot_id']==later['boot_id'] and dt>0,'gap')
    delay=curr['board_dequeue_mono_ns']-curr['v4l2_mono_ns']
    return (delay,dt,delay-dt)


def components(row,prev):
    a=min(row['views'].values(),key=lambda v:v['estimate_ns'])
    start=max(prev,row['rx_ns'])
    d=a['dequeue_ns']
    parts=d,row['rx_ns']-a['estimate_ns']-d,start-row['rx_ns'],row['ready_ns']-start
    require(min(parts)>=0 and sum(parts)==row['age_ns'],'budget mismatch')
    return parts


def run(root,dest):
    rows,_,_=fetch(root,'current')
    base=LIVE_RECORD/'同步影像'
    stats={'camera':{},'sources':{}}
    for c in CAM:
        files=[base/c/x for x in ('events.jsonl','0000008.jsonl','0000009.jsonl')]
        for p in files:stats['sources'][str(p.relative_to(base))]=sha(p)
        setup=jsonl(files[0])[0]
        require(tuple(setup[x] for x in ('width','height','fourcc','fps_num','fps_den'))==
                (1280,720,'MJPG',10,1),'format')
        lookup={n:jsonl(p) for n,p in enumerate(files[1:],8)}
        records=[]
        for r in rows:
            v=r['views'][c]
            f=lookup[v['segment']][v['idx']]
            require(f['boot_id']==setup['boot_id'] and f['sequence']==v['sequence'] and
                f['board_unix_ns']==v['board_ns'] and f['host_rx_mono_ns']==v['host_ns'] and
                f['board_dequeue_mono_ns']-f['v4l2_mono_ns']==v['dequeue_ns'],'wrong metadata')
            records.append(f)
        pairs=[intervals(a,b) for a,b in zip(records,records[1:])]
        stats['camera'][c]=dict(dequeue_ms=describe([r['views'][c]['dequeue_ns']/MS for r in rows]),
            interval_ms=describe([x[1]/MS for x in pairs]),relative_next_ms=describe([x[2]/MS for x in pairs]))
    parts=[components(row,rows[i-1]['ready_ns'] if i else 0) for i,row in enumerate(rows)]
    stats['components_ms']={k:describe([x[i]/MS for x in parts]) for i,k in
        enumerate(('early_to_dequeue','estimated_remaining_to_pair_rx','wait','service'))}
    write(dest/'camera.json',stats)
    print(stats['camera'],stats['components_ms'])


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
