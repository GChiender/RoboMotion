"""Independent, portable evidence check. Does not import the camera or GPU runtime."""
import csv, json, sys
from pathlib import Path
import numpy as np

MS=1_000_000


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def fifo(inbox, duration):
    # For equal-order jobs the finish time is max_j(start_j + sum_{k=j..i} cost_k).
    cumulative=np.cumsum(duration)
    return cumulative+np.maximum.accumulate(inbox-cumulative+duration)


def check_run(root, primary=False):
    report=json.loads((root/'汇总.json').read_text())
    with (root/'逐对.csv').open() as f:
        raw=list(csv.DictReader(f))
    with (root/'预算.csv').open() as f:
        budgets=list(csv.DictReader(f))
    check(len(raw)==4*584 and len(budgets)==16,'rows')
    arms=['base','splitPriority','splitPriority2','base2'] if primary else ['base','split','split2','base2']
    with np.load(root/'时序.npz',allow_pickle=False) as tape:
        stamp=tape['original_stamp']
        deadline=stamp+250*MS-tape['original_uncertainty']
        check(np.array_equal(tape['original_seq'],np.arange(4473,5049)),'source interval')
        check(np.all(np.diff(stamp)>0),'time')
        check(np.all((stamp<=tape['original_dequeue']) & (tape['original_dequeue']<=tape['original_received'])),'clock')
        check(np.all(tape['original_received']<=tape['original_reference']),'release')
        check(np.sum(tape['original_reference'][1:]<=deadline[:-1])==report['historic']['bridged'],'reference')
        check(np.sum(tape['original_received'][1:]>deadline[:-1])==report['historic']['budget_negative'],'negative')
        check(tape['original_seq'][tape['original_strict']==0].tolist()==report['historic']['not_strict'],'links')
        times={'sim36':stamp+36*MS,'nominal100':stamp+100*MS,
               'dequeued':tape['original_dequeue'],'received':tape['original_received']}
        for i,arm in enumerate(arms):
            data=raw[i*584:(i+1)*584]
            check(all(r['arm']==arm and int(r['seq'])==4465+j and int(r['warm'])==(j<8)
                      for j,r in enumerate(data)),'ordering')
            rows=data[8:]
            duration=np.array([int(p['service_ns']) for p in rows],dtype=np.int64)
            check(np.array_equal(duration,tape[arm+'_service']),'cost')
            check(np.isclose(np.median(duration)/MS,report['arms'][arm]['times']['service_ns']['p50'],atol=1e-6),'median')
            for j,row in enumerate(rows):
                check(0<int(row['decode_ns'])<=int(row['first0_ns'])<=int(row['first2_ns'])
                      <=int(row['feature_ns'])<=int(row['done_ns'])==duration[j],'boundary')
                check(any(row[k]=='1' for k in ('full0_alarm','full2_alarm'))==bool(tape['original_alarm'][j]),'alarm')
                check(all(v=='1' for k,v in row.items() if k.endswith('_match')),'recorded decisions')
                check(all(row[k]==raw[8+j][k] for k in ['terminal0','terminal2','detail0','detail2','crops']),'policy')
            for mode,inbox in times.items():
                ready=fifo(inbox,duration)
                diff=deadline[:-1]-ready[1:]
                check(np.array_equal(ready,tape[arm+'_'+mode+'_ready']),'fifo')
                check(np.array_equal(diff,tape[arm+'_'+mode+'_prev_slack']),'margins')
                item,=[q for q in budgets if q['arm']==arm and q['profile']==mode]
                for key,value in [('single',sum(ready<=deadline)),('bridged',sum(diff>=0)),('spare20',sum(diff>=20*MS))]:
                    check(int(item[key])==value==report['arms'][arm]['profiles'][mode][key],key)
    return raw


def check_both(root):
    a=check_run(root)
    b=check_run(root/'优先',True)
    for x,y in zip(a,b,strict=True):
        if x['warm']=='0':
            for k in ('terminal0','terminal2','detail0','detail2'):
                check(x[k]==y[k],'cross-process '+k)
    print('Checked both ABBA groups, 4608 pairs, 9216 views and 18400 transitions.')


if __name__=='__main__':
    check_both(Path(sys.argv[1]))
