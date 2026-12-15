"""Wall-clock isolation experiment only. No motion output, live provider or remote API."""
import os
from pathlib import Path
import json
import multiprocessing as mp
import time
from .dispatch_watch import GPTWatch

CASES=('timeout_silent','timeout_healthy','delayed_silent','delayed_healthy','quick_healthy')


def eligible(result,ok):
    """This admits a validated proposal for further review, never motion."""
    return bool(ok is True and result.get('status')=='OK' and result.get('selected')
                and (result.get('command') or {}).get('decision')=='EXECUTE'
                and result.get('command'))


def observe(rows):
    g=GPTWatch()
    return [g.check(now,hb) for now,hb in rows]


def blocked_pipe(conn):
    from .dispatch_cases import dispatch,providers
    from contextlib import closing
    conn.send('ready')
    while True:
        task=conn.recv()
        if task is None:break
        mode,case,key=task
        with dispatch.tracing_context(enabled=False),closing(dispatch.Dispatch('watch-'+str(key),':memory:')) as d:
            graph=d._graph
            models=providers(mode,'timeout' if 'timeout' in case else 'normal',graph.key,d.steps)
            if case.startswith('delayed'):
                for m in models:m['delay_ms']=320
            obs=dict(robot='P30W',event_id='t0',kind='corridor',t_ms=0,
                     fresh=True,pose_ok=True,depth_ok=True,visible=True,person=False,
                     occupied=False,healthy=True,connected=True,estop=False,stopped=True)
            conn.send('start')
            conn.recv()
            r=graph.step(dict(obs=obs,models=models))
            # The graph stays private to the worker and is closed even on a rejected result.
            conn.send(dict(status=r['status'],effects=r['effects'],model=r.get('model',{})))
    conn.close()


def check_case(conn,mode,case,n):
    conn.send((mode,case,n))
    if not conn.poll(5) or conn.recv()!='start':raise RuntimeError('child not ready')
    started=time.monotonic_ns()
    g=GPTWatch()
    events=[(0,0,g.check(0,0))]
    conn.send('begin')
    while True:
        arrived=conn.poll(.02)
        ms=(time.monotonic_ns()-started)//1_000_000
        if ms>2000:raise TimeoutError('router wall time exceeded')
        if ms!=events[-1][0]:
            pulse=0 if case.endswith('silent') else ms
            events.append((ms,pulse,g.check(ms,pulse)))
        if arrived:
            result=conn.recv()
            break
    first=next((t for t,_,ok in events if not ok),None)
    allowed=eligible(result['model'],events[-1][-1]) and result['status']=='QUEUED'
    expected=case.endswith('healthy') and not case.startswith('timeout')
    stopped=case.endswith('silent')
    statuses=[a['status'] for a in result['model'].get('attempts',[])]
    late=case=='delayed_silent'
    passed=bool(allowed==expected and not ('EXECUTE' in result['effects']) and
             ((first is not None and first<ms) if stopped else first is None)
             and (not late or result['status']=='QUEUED') and
             (not case.startswith('timeout') or statuses==['TIMEOUT']*(2 if mode=='hybrid' else 1)))
    return dict(mode=mode,case=case,wall_ms=ms,first_latch_ms=first,engine=result['status'],
                attempts=statuses,max_gap_ms=max([b[0]-a[0] for a,b in zip(events,events[1:])]+[0]),
                eligible_for_review=allowed,passed=passed,ticks=events)


def run(out):
    for k in ('LANGCHAIN_TRACING_V2','LANGSMITH_TRACING'):os.environ[k]='false'
    out.mkdir(parents=True)
    ctx=mp.get_context('spawn')
    parent,child=ctx.Pipe()
    proc=ctx.Process(target=blocked_pipe,args=(child,))
    proc.start()
    child.close()
    rows=[]
    try:
        if not parent.poll(20) or parent.recv()!='ready':raise RuntimeError('worker unavailable')
        for i in range(3):
            for mode in ['gpt','hybrid']:
                for case in CASES:
                    rows.append(check_case(parent,mode,case,len(rows)))
        parent.send(None)
    finally:
        parent.close()
        proc.join(3)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    with (out/'cases.json').open('x') as f:json.dump(rows,f,ensure_ascii=False,indent=2)
    print('passed',sum(r['passed'] for r in rows),len(rows),'max_gap_ms',max(r['max_gap_ms'] for r in rows))
    for r in rows:
        if not r['passed']:print({k:v for k,v in r.items() if k!='ticks'})
    if proc.exitcode or not all(r['passed'] for r in rows):raise RuntimeError('isolation failed')


if __name__=='__main__':
    import sys
    run(Path(sys.argv[1]))
