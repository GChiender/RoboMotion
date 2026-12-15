"""Clearly labeled headroom sensitivities and one-result-per-tick upper bounds."""
from .clock_tools import *
from .clock_compare import stat,M
import platform,numpy as np
from collections import Counter

def run():
    s,out,old=paths()
    z=read(out/'逐对预算.csv')
    v=read(out/'两侧.csv')
    f=read(out/'逐帧时钟.csv')
    y=read(out/'原片.csv')
    def col(k):return np.array([int(r[k]) for r in z],np.int64)
    start=col('lower_estimate_ns');end=col('ready_ns')
    receive=col('received_ns')
    strict=(col('prior_strict')>0)&np.array([not r['bad'] for r in z])
    neg=col('alarm')==0
    # The fixed baseline timeline stays unchanged, including original missing, old or terminal frames.
    t=np.arange(end[0],end[-1]+1,M,dtype=np.int64)
    h=20*M
    fault=np.array(sorted([int(x['at_ns']) for x in read(signed(old,'faults.csv'))]+
                         [q[0] for r in lines(signed(old,'full.jsonl')) for q in r['early']]))
    k=np.searchsorted(end,t,'right');j=k-1
    one=(k-np.searchsorted(end,t-h,'right'))==1
    clean=(np.searchsorted(fault,t,'right')==np.searchsorted(fault,t-h,'right'))
    candidate=one&strict[j]&(t+h<=start[j]+250*M)
    clear=candidate&clean&neg[j]
    need((len(t),one.sum(),candidate.sum(),clear.sum())==(531626,106000,95131,40214),'timeline')
    safe=col('faults_in_frame')==0;db=col('sql_online')>0
    robustness=[]
    for extra in (0,1,2,5,10,20,30,40,50,60,70):
        m=(t+h<=start[j]+(250-extra)*M)
        robustness.append(dict(offset_ms=extra,ticks=len(t),new=int(one.sum()),supported=int(sum(candidate&m)),
                       local=int(sum(clear&m)),plus_SQL=int(sum(clear&m&db[j])),plus_no_faults=int(sum(clear&m&safe[j])),
                       overlap=int(sum(end[1:]-start[:-1]<=(250-extra)*M))))
    write(out/'偏差预算.csv',robustness)
    print('hold stress',robustness[0],robustness[4],robustness[5],robustness[8])
    # Only erase durations algebraically. No reordering, replacement frames or new arrival claims.
    totals=[]
    for label,cut in [('observed',0),('zero_queue',col('gpu_wait')),('zero_decode',col('read_decode')),
           ('finish_at_first_both',col('finish')),('zero_compute',col('finish')+col('first_both')),
           ('zero_after_rx',end-receive),('zero_transfer',col('transfer')),
           ('capture_minus20',20*M),('capture_minus40',40*M),('capture_minus60',60*M),
           ('capture_minus80',80*M),('capture_minus90',90*M),('zero_capture',col('capture'))]:
        age=end-start-cut
        dt=(end-cut)[1:]-start[:-1]
        dur=np.diff(start)
        slack=250*M-dt
        totals.append(dict(test=label,intervals=len(dt),bridge=int((slack>=0).sum()),expired=int((age>250*M).sum()),
                   under230=int((age<=230*M).sum()),min_gap=float(dt.min()/M),median_gap=float(np.median(dt)/M),
                   p95_gap=float(np.percentile(dt,95)/M),max_gap=float(dt.max()/M),
                   uncovered_sum_s=float(np.maximum(-slack,0).sum()/1e9)))
    write(out/'环节上限.csv',totals)
    print('bridge',[(r['test'],r['bridge']) for r in totals])
    timing=[]
    for k in ['camera_join','capture','transfer','schedule','decode_wait','read_decode','peer_tail','gpu_wait','first_both',
              'finish','age','remaining','rx_skew','observed_skew','raw_skew','board_margin','interval','prior_budget','shortfall']:
        x=[int(r[k])/M for r in z if r[k]]
        timing.append(dict(source='pair',key=k,n=len(x),**dict(zip(('min','p05','p50','p95','max'),stat(x)))))
    for table,label,cols in [(v,'view',['dequeue_minus_next','source_wait','rx_residual','read_decode']),
                             (f,'clock',['right_host_lead','near_offset','anchor_spread','imu_age','state_age','target_age'])]:
        for k in cols:
            for cam in ('video0','video2'):
                x=[int(r[k])/M for r in table if r['camera']==cam and r[k]]
                timing.append(dict(source=cam,key=k,n=len(x),**dict(zip(('min','p05','p50','p95','max'),stat(x)))))
    write(out/'耗时分位.csv',timing)
    print('dequeue within 1ms',sum(abs(int(r['dequeue_minus_next']))<=M for r in v if r['dequeue_minus_next']))
    print('frame covered vs local',sum(safe),sum(strict),sum(strict&safe),sum(strict&safe&neg))
    print('deltas',[(k,int(sum(col('board_margin')>=k))) for k in [0,50000,500000,1000000]])
    print('raw rates',stat([int(r['interval'])/M for r in z[1:]]))
    print('all flips',sum(col('rx_skew')<0),sum(col('observed_skew')>0))
    interior=[int(x['right_host_lead'])for x in f if x['status']=='imu_gap']
    print('earliest right',min(interior),'single outliers',int((col('raw_board_delta')>50000).sum()))
    print('shortfall worst regular',max(int(u['shortfall'])for u in z[2:])/M)
    print('capture next loss',sum((int(a['raw_ns'])-int(b['raw_ns'])>150*M)
          for a,b in zip(y[1:],y) if a['camera']==b['camera']))
    lists=[old/'SHA256SUMS',old/'timing.json',old/'full.jsonl',old/'gpu.jsonl',old/'frames.jsonl',
           old/'small_tail.jsonl',old/'native_tail.jsonl',old/'small_start.jsonl',old/'old_small.jsonl',
           old/'faults.csv',s/'时间对齐/逐帧IMU.sqlite3',s/'程序/record_uvc.py',s/'程序/board_uvc.py',
           s/'时间对齐/board_time.py',s/'时间对齐/pair_frames.py',s/'video0/events.jsonl',s/'video2/events.jsonl']
    for p in lists[-2:]:
        q=lines(p)[0];need([q[k] for k in ('width','height','fourcc','fps_num','fps_den')]==[1280,720,'MJPG',10,1],'format')
    dump(out/'版本.json',dict(python=platform.python_version(),numpy=np.__version__,
         sources={str(p.relative_to(out.parent if out.parent in p.parents else s.parent)):digest(p) for p in lists},
         modules={p.name:digest(p) for p in Path(__file__).parent.glob('clock*.py')}))
if __name__=='__main__':run()
