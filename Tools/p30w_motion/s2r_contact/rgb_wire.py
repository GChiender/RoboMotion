"""Independent capture signatures. No bandwidth, exposure timestamp or network causal claim."""
from pathlib import Path
import csv,sys
import numpy as np
from s2r_rgb import fresh
from s2r_rgb.inputs import MS,jsonl,require,write,sha
from s2r_recheck.rgb_report import csv_write
from .rgb_effect import elapsed

def cadence(stamps,dequeued):
    require(len(stamps)==len(dequeued) and all(y>x for x,y in zip(stamps,stamps[1:])),'camera stamps')
    return [d-t for d,t in zip(dequeued[:-1],stamps[1:])]


def budget(prior,received,offset):
    return prior+250*MS-offset-received


def run(folder):
    src=folder/'frames.csv'
    with src.open(encoding='utf-8-sig') as f:rows=list(csv.DictReader(f))
    report=dict(source=sha(src),code=sha(Path(__file__)))
    offsets={}
    for j,cam in enumerate(fresh.CAMS):
        records={n:jsonl(fresh.SOURCE/'同步影像'/cam/f'{n:07d}.jsonl') for n in (8,9)}
        pack=[records[int(x['segment'])][int(x['idx'])] for x in rows[j::2]]
        require([x['sequence'] for x in pack]==list(range(4473,5049)),'gap')
        delta=cadence([x['v4l2_mono_ns'] for x in pack],[x['board_dequeue_mono_ns'] for x in pack])
        offsets[cam]=delta
        report[cam]=dict(dequeue_vs_next=elapsed(delta),within_ms=sum(abs(x)<=MS for x in delta))
    def vec(j,k):return np.array([int(x[k]) for x in rows[j::2]],np.int64)
    a,b=vec(0,'host_ns'),vec(1,'host_ns')
    sizes=vec(0,'byte_count')
    lo=np.minimum(vec(0,'causal_est_ns'),vec(1,'causal_est_ns'))
    q=np.maximum(vec(0,'clock_uncertainty_ns'),vec(1,'clock_uncertainty_ns'))
    spent=budget(lo[:-1],np.maximum(a,b)[1:],q[:-1])
    report.update(budget_ms=elapsed(spent),before_arrival=(np.flatnonzero(spent<0)+1).tolist(),
                  rx_gap_bytes_r=float(np.corrcoef(a-b,sizes)[0,1]),video2_last=np.flatnonzero(a<b).tolist(),
                  video0_transit_bytes_r=float(np.corrcoef(vec(0,'transit_est_ns'),sizes)[0,1]))
    old=folder.parent/'实速回放01/空档.csv'
    with old.open(encoding='utf-8-sig') as f:
        prior=[int(v['budget_after_pair_rx_ns'])for v in csv.DictReader(f) if v['mode']=='async' and v['stage']=='full']
    np.testing.assert_array_equal(spent,prior)
    report['prior_sha']=sha(old)
    table=[]
    for n,remaining in enumerate(spent,1):
        table.append(dict(batch=n,budget_after_pair_ns=int(remaining),rx0_minus_rx2_ns=int(a[n]-b[n]),
             video0_bytes=int(sizes[n]),video2_bytes=rows[2*n+1]['byte_count'],
             prev_dq0_vs_stamp_ns=offsets['video0'][n-1],prev_dq2_vs_stamp_ns=offsets['video2'][n-1]))
    csv_write(folder/'source_limits.csv',table)
    write(folder/'source_limits.json',report)
    print(report)

if __name__=='__main__':run(Path(sys.argv[1]))
