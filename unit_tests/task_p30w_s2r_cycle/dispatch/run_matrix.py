"""Reproduce the baseline and watch matrices. No physical simulation or model traffic."""
from pathlib import Path
import os
import sys
import json
import csv
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing

for flag in ('LANGCHAIN_TRACING_V2','LANGSMITH_TRACING'):
    os.environ[flag]='false'
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'Tools/p30w_motion'))
from s2r_cycle import dispatch_cases as dc,dispatch_watch
from s2r_cycle.dispatch_cases import MODES,check,sha,dispatch

WATCH={'normal':'持续有效心跳','boundary':'心跳年龄恰为 200 ms','missing':'启动前证据缺失',
       'queued':'已入队待首动作','moving':'动作执行中断连','receipt':'回执同帧断连',
       'next':'下一动作启动前','inspect':'检查站拍照中','home':'返航动作中',
       'expired':'心跳过期 201 ms','silent':'最后心跳后静默两个周期'}


def watched(sid,counts,mode,case):
    watch=dispatch_watch.GPTWatch()
    check(case in WATCH,'watch case')
    with dispatch.tracing_context(enabled=False),closing(dispatch.Dispatch(f'{sid}-{mode}-{case}',':memory:',counts)) as d:
        graph=d._graph
        active=None
        cursor=0
        trace=[]
        fault=None
        first_inspect=next(i for i,step in enumerate(d.steps) if step['skill']=='inspect')
        # Every task gets an acceptance, running observation and receipt in separate ticks.
        inject={'normal':None,'boundary':None,'missing':0,'queued':1,'moving':2,'receipt':3,'next':4,
                'inspect':3*first_inspect+2,'home':3*len(d.steps)-1,'expired':2,'silent':3}[case]
        end=3*len(d.steps) if inject is None else inject+3
        for i in range(end+1):
            t=200*i
            hb=t
            if case=='boundary':
                hb=max(0,t-200)
            if case=='silent' and i in (2,3):
                hb=200
            gpt=True
            if i==inject:
                if case=='missing':
                    hb=None
                elif case=='expired':
                    hb=t-201
                elif case!='silent':
                    gpt=False
            connected=watch.check(t,hb,gpt_ok=gpt)
            stopped=(i%3!=2 or (inject is not None and i>inject))
            obs=dict(robot='P30W',event_id=f't{t}',kind='corridor',t_ms=t,
                     fresh=True,pose_ok=True,depth_ok=True,visible=True,person=False,occupied=False,
                     healthy=True,connected=connected,estop=False,stopped=stopped)
            models=dc.providers(mode,'normal',graph.key,d.steps) if i==0 else []
            # Match the cached-provider failure probe in addition to explicit heartbeat loss.
            if inject is not None and i>=inject and i>0:
                models=dc.providers(mode,'disconnect' if i==inject else 'normal',graph.key,d.steps)
            tick=dict(obs=obs,models=models)
            if active and stopped and i%3==0:
                tick['feedback']=dict(robot='P30W',action_id=active,success=True,stopped=True,error_m=.02,error_deg=1.)
            r=graph.step(tick)
            if inject is not None and i>=inject:
                if i==inject:
                    fault=watch.reason
                check(not connected and fault is not None and watch.reason==fault,'watch released')
                check(r['status']=='REVIEW' and r['reason']=='lost_connected'
                      and set(r['effects'])=={'STOP','ALERT'} and 'model' not in r
                      and r['cursor']==cursor,'fault escaped')
            elif i==0:
                check(connected and r['status']=='QUEUED' and r['model']['command']['steps']==d.steps
                      and r['model']['selected']==('local_script' if mode=='hybrid' else 'gpt_script')
                      and r['effects']==[],'initial')
            elif i%3==1:
                active=f'{graph.key}:0:{cursor}'
                check(connected and r['status']=='ACCEPTED' and r['action_id']==active
                      and r['action']==d.steps[cursor] and r['effects']==['EXECUTE'],'action')
            elif i%3==2:
                check(connected and r['status']=='RUNNING' and r['action_id']==active,'run')
            else:
                cursor+=1
                active=None
                check(connected and r['status']==('COMPLETED' if cursor==len(d.steps) else 'STEP_DONE')
                      and r['feedback']==tick['feedback'],'receipt')
            check(cursor==r['cursor'],'cursor')
            trace.append(dict(t=t,hb=hb,gpt_ok=gpt,connected=connected,status=r['status'],effects=r['effects'],
                              cursor=cursor,fb='feedback' in tick))
        check(cursor==(len(d.steps) if inject is None else max(0,(inject-1)//3)),'unexpected progress')
        return dict(scene=sid,mode=mode,case=case,fault=fault,steps=len(d.steps),cursor=cursor,
                    fault_ms=None if inject is None else inject*200,end=trace[-1]['status'],trace=trace)


def run_map(job):
    sid,counts=job
    return [watched(sid,counts,mode,case) for mode in MODES for case in WATCH]


def main(base,dest):
    if not dest.exists():
        dc.evidence(*dc.batch(base),dest)
    old=json.loads((dest/'summary.json').read_text())
    check(old['script_sha256']==sha(dc.__file__) and old['events_sha256']==sha(dest/'events.json')
          and old['table_sha256']==sha(dest/'调度试验.csv') and
          all(sha(p)==v for p,v in old['sources'].items()),'baseline integrity')
    jobs,_=dc.schedule(base)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[r for group in pool.map(run_map,jobs) for r in group]
    check(len(rows)==len(set((r['scene'],r['mode'],r['case']) for r in rows))==36*2*len(WATCH),'count')
    fpath=dest/'心跳复核.csv'
    summary=[dict({k:v for k,v in r.items() if k!='trace'},scenario=WATCH[r['case']],
                  branch=MODES[r['mode']]) for r in rows]
    with fpath.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    with fpath.open(encoding='utf-8-sig') as f:
        check(list(csv.DictReader(f))==[{k:str(v) if v is not None else '' for k,v in r.items()} for r in summary],
              'CSV readback')
    totals=dict(cases=len(rows),events=sum(len(r['trace']) for r in rows),
                completed=sum(r['end']=='COMPLETED' for r in rows),
                latched=sum(r['end']=='REVIEW' for r in rows))
    doc=dict(totals=totals,script=sha(__file__),watch=sha(dispatch_watch.__file__),csv=sha(fpath),
             baseline=sha(dest/'summary.json'),max_age_ms=dispatch_watch.GPTWatch.MAX_AGE_MS,
             scope='offline synthetic heartbeat on local clock, ongoing local ticks required; no physical action',rows=rows)
    path=dest/'watch.json'
    with path.open('x') as f:
        json.dump(doc,f,allow_nan=False,separators=(',',':'))
    check(doc==json.loads(path.read_text()),'watch readback')
    print(totals)


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
