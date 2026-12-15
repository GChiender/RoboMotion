"""Offline scripted model boundary through the installed local P30W task graph."""
from concurrent.futures import ProcessPoolExecutor
from contextlib import closing
from collections import Counter
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

if __name__=='__main__':
    for flag in ('LANGCHAIN_TRACING_V2','LANGSMITH_TRACING'):
        os.environ[flag]='false'
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from patrol30 import dispatch

MODES={'hybrid':'混合架构','gpt':'GPTAgent'}
INVALID={'timeout':'TIMEOUT','disconnect':'ERROR','malformed':'INVALID',
         'wrong_task':'INVALID','wrong_request':'INVALID','wrong_robot':'INVALID'}
CASES={'normal':'完整授权路线','no_models':'无提供者','timeout':'全部响应超时','disconnect':'全部连接失败',
       'malformed':'无效 JSON','wrong_task':'跨步改任务','wrong_request':'旧请求编号','wrong_robot':'机型错误',
       'hold':'合法 HOLD 优先','review':'合法 REVIEW 优先','stale':'上一动作回执抵达新动作',
       'duplicate':'重复同一到位事件','expired':'动作 30 秒到期出现回执','link_down':'中途观测断连',
       'prefix':'单步授权用完后断供','cached':'整条路线入队后仅提供者失联',
       'observation_gap':'观测中断 400 ms','person':'下一帧出现行人','rejected_motion':'未停稳回执'}
FALLBACK={'local_fail':'首选异常后合法备用','local_timeout':'首选超时后合法备用'}


def check(test,reason):
    if not test:
        raise ValueError(reason)


def invariant(status,effects,authorized,before,after):
    check(('EXECUTE' in effects)==(status=='ACCEPTED'),'effect mismatch')
    advance=status in ('COMPLETED','STEP_DONE')
    check(after==before+int(advance),'unexpected cursor advance')
    if advance or status in ('ACCEPTED','RUNNING'):
        check(authorized is not None and before<authorized,'unapproved action or receipt')
    if status in ('HOLD','REVIEW'):
        check('STOP' in effects,'missing stop')


def proposal(name,kind,request_id,route):
    reply=dict(version='1.0',request_id=request_id,robot='P30W',decision='EXECUTE',steps=route)
    if kind=='disconnect':
        return dict(name=name,error=True)
    if kind=='malformed':
        return dict(name=name,reply='{')
    if kind=='wrong_task':
        reply['steps']=[dict(skill='return_home')]
    if kind=='wrong_request':
        reply['request_id']='expired:P30W:1:0:0:t0'
    if kind=='wrong_robot':
        reply['robot']='P30'
    if kind in ('hold','review'):
        reply.update(decision=kind.upper(),steps=[])
    if kind=='prefix':
        reply['steps']=route[:1]
    return dict(name=name,reply=reply,delay_ms=650 if kind=='timeout' else 0)


def providers(mode,case,key,steps):
    if case=='no_models':
        return []
    kinds=[case] if mode=='gpt' else [case,case if case in INVALID else 'normal']
    if case in FALLBACK:
        check(mode=='hybrid','no fallback for GPTAgent')
        kinds=['timeout' if case=='local_timeout' else 'disconnect','normal']
    names=['gpt_script'] if mode=='gpt' else ['local_script','gpt_script']
    return [proposal(n,k,key+':0:0:t0',steps) for n,k in zip(names,kinds)]


def run_case(sid,counts,mode,case):
    check(mode in MODES and (case in CASES or (mode=='hybrid' and case in FALLBACK)),'invalid case')
    with dispatch.tracing_context(enabled=False),closing(dispatch.Dispatch(f'{sid}-{mode}-{case}',':memory:',counts)) as d:
        # Dispatch.tick always injects local_rules. Use its actual Engine to vary the provider list.
        graph=d._graph
        def action(n):
            return f'{graph.key}:0:{n}'
        trace=[]
        authorized=None
        cursor=0
        def step(t,expected,models=None,fb=None,person=False,connected=True,stopped=True):
            nonlocal authorized,cursor
            obs=dict(robot='P30W',event_id=f't{t}',kind='person' if person else 'corridor',t_ms=t,
                     fresh=True,pose_ok=True,depth_ok=True,visible=True,person=person,occupied=False,
                     healthy=True,connected=connected,estop=False,stopped=stopped)
            tick=dict(obs=obs,models=models or [])
            if fb is not None:
                tick['feedback']=dict(robot='P30W',action_id=action(fb),success=True,stopped=stopped,
                                      error_m=.02,error_deg=1.)
            result=graph.step(tick)
            s=result['status']
            check(s==expected,f'{case} {t} expected {expected}, got {s} {result["reason"]}')
            ledger=json.loads(graph.db.execute('select state from sessions where mission=?',(graph.key,)).fetchone()[0])
            next_idx=ledger['cursor']
            invariant(s,result['effects'],authorized,cursor,next_idx)
            if s=='QUEUED':
                model=result['model']
                cmd=model['command']
                check(cmd['decision']=='EXECUTE' and cmd['request_id']==action(cursor)+f':t{t}'
                      and cmd['robot']=='P30W' and cmd['steps']==ledger['queue']
                      and cmd['steps']==d.steps[cursor:cursor+len(cmd['steps'])],'wrong authorization')
                authorized=cursor+len(cmd['steps'])
            if s=='ACCEPTED':
                check(result['action']==d.steps[cursor] and result['action_id']==action(cursor),'action order')
            if s in ('STEP_DONE','COMPLETED'):
                check(fb==cursor and result['feedback']==tick['feedback'],'wrong receipt advanced')
            if s=='DUPLICATE':
                check(not result['effects'] and result['prior_status']=='STEP_DONE','replay side effect')
            elif s=='REVIEW':
                check('ALERT' in result['effects'],'review alert')
            if authorized is None:
                check(not ledger['queue'] and ledger['active'] is None,'unapproved queue')
            cursor=next_idx
            trace.append(dict(t=t,connected=connected,person=person,stopped=stopped,receipt=fb,
                              providers=[v['name'] for v in models or []],status=s,cursor=cursor,reason=result['reason'],effects=result['effects'],
                              provider_call='model' in result,active=ledger['active']))
            return result

        initial=providers(mode,case,graph.key,d.steps)
        first_status=('REVIEW' if case=='review' else 'HOLD' if case in INVALID or case in ('hold','no_models')
                      else 'QUEUED')
        first=step(0,first_status,models=initial)['model']
        attempts=[a['status'] for a in first['attempts']]
        expected=[INVALID[case]]*len(initial) if case in INVALID else [] if not initial else ['OK']
        if case in FALLBACK:
            expected=['TIMEOUT' if case=='local_timeout' else 'ERROR','OK']
        check(expected==attempts,'router result')
        selected=first['selected']
        check(selected==(initial[len(expected)-1]['name'] if expected and expected[-1]=='OK' else None),
              'unexpected provider')
        failed=providers(mode,'disconnect',graph.key,d.steps)
        if first_status!='QUEUED':
            step(200,'REVIEW' if case=='review' else 'HOLD')
        elif case=='person':
            step(200,'HOLD',person=True)
        elif case=='normal' or case in FALLBACK:
            for n in range(len(d.steps)):
                step(200+400*n,'ACCEPTED')
                step(400+400*n,'COMPLETED' if n==len(d.steps)-1 else 'STEP_DONE',fb=n)
            check(cursor==len(d.steps),'incomplete')
        else:
            step(200,'ACCEPTED')
            if case=='observation_gap':
                check(step(600,'REVIEW')['reason']=='observation_gap','guard gap')
            elif case=='link_down':
                step(400,'REVIEW',connected=False,stopped=False)
                step(600,'REVIEW',connected=True,fb=0)
            elif case=='rejected_motion':
                step(400,'REVIEW',fb=0,stopped=False)
            elif case=='expired':
                for ms in range(400,30200,200):
                    step(ms,'RUNNING',stopped=False)
                check(step(30200,'REVIEW',fb=0)['reason']=='action_timeout','expiry')
            elif case=='cached':
                step(400,'RUNNING',models=failed,stopped=False)
                step(600,'STEP_DONE',models=failed,fb=0)
                step(800,'ACCEPTED',models=failed)
                check(not any(event['provider_call'] for event in trace[1:]),'unexpected model refresh')
            else:
                step(400,'STEP_DONE',fb=0)
                if case=='stale':
                    step(600,'ACCEPTED')
                    check(step(800,'REVIEW',fb=0)['reason']=='unmatched_receipt','stale')
                elif case=='duplicate':
                    step(400,'DUPLICATE',fb=0)
                elif case=='prefix':
                    step(600,'HOLD',models=failed)
                    check(cursor==1 and authorized==1,'prefix advanced')
        count=graph.db.execute('select count(*) from events').fetchone()[0]
        check(count==len(trace)-int(case=='duplicate'),'ledger count')
        return dict(scene=sid,mode=mode,case=case,steps=len(d.steps),selected=selected,attempts=attempts,
                    elapsed_ms=first['elapsed_ms'],execute=sum('EXECUTE' in r['effects'] for r in trace),
                    first_reason=trace[0]['reason'],cursor=cursor,end=trace[-1]['status'],reason=trace[-1]['reason'],events=count,
                    trace=trace)


def run_map(item):
    sid,counts=item
    rows=[]
    for mode in MODES:
        for case in (CASES|FALLBACK if mode=='hybrid' else CASES):
            rows.append(run_case(sid,counts,mode,case))
    return rows


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def schedule(base):
    sources={}
    jobs=[]
    for n in range(1,37):
        sid=f'P{n:02d}'
        path=base/('调度验证_v1' if n<=30 else '新图复验')/sid/'map.json'
        m=json.loads(path.read_text())
        check(m['id']==sid and len(m['tasks'])==sum(m['counts'])+3,'map id/count')
        steps=dispatch._route(m['counts'])
        for i,(actual,task) in enumerate(zip(steps,m['tasks'])):
            target=('checkpoint','blue_corner','front_desk','elevator')[task[0]]
            expect=(dict(skill='return_home') if i==len(steps)-1
                    else dict(skill='inspect' if task[3] else 'navigate',target=target))
            check(actual==expect,'map action projection')
        sources[str(path)]=sha(path)
        jobs.append((sid,m['counts']))
    return jobs,sources


def batch(base):
    jobs,sources=schedule(base)
    for module in (dispatch,dispatch.engine,sys.modules['interlocks'],sys.modules['router'],sys.modules['protocol']):
        sources[str(module.__file__)]=sha(module.__file__)
    with ProcessPoolExecutor(max_workers=6) as pool:
        rows=[row for group in pool.map(run_map,jobs) for row in group]
    check(len(rows)==len(set((r['mode'],r['scene'],r['case']) for r in rows))==
          (len(CASES)*2+len(FALLBACK))*36,'inventory')
    check(all(sha(p)==s for p,s in sources.items()),'inputs changed')
    return rows,sources


def summarize(rows):
    out={}
    for mode in MODES:
        group=[r for r in rows if r['mode']==mode]
        result={}
        for case in (CASES|FALLBACK if mode=='hybrid' else CASES):
            runs=[r for r in group if r['case']==case]
            check(len(runs)==36,'incomplete')
            result[case]=dict(runs=len(runs),end=dict(Counter(r['end'] for r in runs)),
                              chosen=dict(Counter(r['selected'] or 'none' for r in runs)),
                              execution_effects=sum(r['execute'] for r in runs),
                              credited_steps=sum(r['cursor'] for r in runs),
                              first_route_ms=[op(r['elapsed_ms'] for r in runs) for op in (min,max)])
        out[mode]=result
    return out


def evidence(rows,sources,dest):
    summary=summarize(rows)
    dest.mkdir(parents=True,exist_ok=False)
    table=dest/'调度试验.csv'
    flat=[dict({k:v for k,v in row.items() if k!='trace'},attempts='/'.join(row['attempts']),
               branch=MODES[row['mode']],scenario=(CASES|FALLBACK)[row['case']]) for row in rows]
    with table.open('x',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]))
        writer.writeheader()
        writer.writerows(flat)
    with table.open(encoding='utf-8-sig') as f:
        check(list(csv.DictReader(f))==[{k:str(v) if v is not None else '' for k,v in row.items()} for row in flat],
              'CSV readback')
    # Keep full decision events apart from the small index.
    traces=dest/'events.json'
    with traces.open('x') as f:
        json.dump(rows,f,allow_nan=False,separators=(',',':'))
    check(json.loads(traces.read_text())==rows,'trace readback')
    doc=dict(script_sha256=sha(__file__),sources=sources,case_names=CASES|FALLBACK,architectures=MODES,
             table_sha256=sha(table),events_sha256=sha(traces),total=len(rows),summary=summary,
             limits=['scripted providers only','synthetic feedback, no physics','no hardware, no live model',
                     'an approved queue can continue despite candidate errors unless connected=false'],
             online_gpt_verified=False,physical_validation=False,
             model_loss_auto_stop_confirmed=False,ungrounded_execution_detected=False)
    audit=dest/'summary.json'
    with audit.open('x') as f:
        json.dump(doc,f,ensure_ascii=False,indent=2,allow_nan=False)
    check(json.loads(audit.read_text())==doc,'summary readback')
    return summary
