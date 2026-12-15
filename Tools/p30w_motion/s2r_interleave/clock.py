"""Compare elapsed time from scheduled pair arrival to ordered V10 readout."""
from s2r_rate.clock import HERE as PREVIOUS,observations,MS,WARM,require,sha,delivered
from s2r_linkbudget.budget import TTL,CALL
from s2r_gapstudy.review import read
from functools import lru_cache
HERE=PREVIOUS.parents[1]/'task_p30w_s2r_interleave/main'
PIN='5f9ea5d1569d7ab0e7610e5f420feaa75a3fd9e609209237f3c1b0206cf5a112'
PLAN='00f5dc78f1f86a02f07b0d7106c7fd17b691f84513c4a57861a00ca5f9e6b7e2'
CSV=HERE.parent/'overlap/正式/逐对.csv'
STRIDES={'serial15':2,'overlap15':2,'serial10':3,'overlap10':3}

def judge(previous,commit,phase=0):
    if not (all(type(x) is int for x in (previous,commit,phase)) and 0<=phase<CALL):
        raise ValueError('use integer ns and a phase within one tick')
    deadline=(previous+TTL-phase)//CALL*CALL+phase
    return deadline,commit>deadline

def latencies(rows,rx):
    result=[]
    for i,(r,t) in enumerate(zip(rows,rx,strict=True)):
        seq,due,submit,start,finish=map(lambda k:int(r[k]),('seq','due_ns','submit_ns','begin_ns','finish_ns'))
        if not (seq==4473+i and t-rx[0]==due<=submit<=start<finish and
                (not i or finish>int(rows[i-1]['finish_ns']))):
            raise ValueError('mismatched pair or timing')
        result.append(finish-due)
    return result

def project(frames,elapsed):
    if not elapsed or not all(type(x) is int and x>0 for x in elapsed):
        raise ValueError('nonpositive latency')
    previous,commit=WARM,-CALL
    for i,(seq,f,r,dq,m,rx,_,d,b) in enumerate(frames):
        j=i%len(elapsed)
        ready=rx+elapsed[j]
        commit=max(ready,commit+CALL)
        deadline,late=judge(previous,commit)
        yield dict(seq=seq,measure_seq=4473+j,cycle=i//len(elapsed),d_seq=d,b_seq=b,
            front_ns=f,rear_ns=r,dq_ns=dq,rx_ns=rx,margin_ns=m,latency_ns=elapsed[j],
            ready_ns=ready,commit_ns=commit,use_ns=delivered(commit),previous_ns=previous,
            deadline_ns=deadline,slack_ns=deadline-commit,late=int(late))
        previous=f-m

@lru_cache(None)
def trace(arm):
    from .pins import TABLE
    require(sha(CSV)==TABLE and arm in STRIDES,'batch mismatch')
    rows=[r for r in read(CSV) if r['arm']==arm and r['warm']=='0']
    frames=observations(STRIDES[arm],None)
    require(len(rows)==576 and all(u[5]<v[5] for u,v in zip(frames,frames[1:])),'arrival')
    return list(project(frames,latencies(rows,[x[5] for x in frames[:576]])))
