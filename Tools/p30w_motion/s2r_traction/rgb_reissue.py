"""Agent-only cadence replay on legacy physical traces. Do not integrate the plant twice."""
from pathlib import Path
from contextlib import closing
from concurrent.futures import ProcessPoolExecutor
import json,sys
import numpy as np
from s2r_rgb.inputs import jsonl,lines,sha,require,write
from s2r_recheck.rgb_report import csv_write
from s2r_cycle.rooms import coupled
from s2r_cycle.dispatch_watch import GPTWatch


def compare(job):
    folder,row,layout,src=job
    name=row['id']+'-legacy-'+row['case']
    with np.load(src/(name+'.npz')) as z:
        previous=np.vstack((z['initial'],z['plant'][:-1]))
        req=z['request']
    events={e['t']:e for e in jsonl(src/(name+'.jsonl'))}
    counts,tasks=coupled.plan(layout)
    _,goal,h,_=tasks[0]
    watchdog=GPTWatch()
    summaries=[];holds=0;stop=None
    with closing(coupled.Dispatch(name,':memory:',counts)) as graph:
        for i,state in enumerate(previous):
            t=20*i
            e=events.get(t)
            if t%200==0 or (e and not e['observation']['admit'] and stop is None):
                d=e['observation']
                allow=d['admit'] and d['proof'] and stop is None
                reply=graph.tick(t,e['stopped'],person=d['person'],occupied=d['block'],healthy=not d['invalid'],
                      visible=bool(allow or d['person'] or d['block']),connected=watchdog.check(t,t),
                      clearance_confirmed=allow)
                if not d['admit'] and stop is None:stop=t
                summaries.append(dict(t=t,reply=reply))
            if e and e['age'] is not None and reply['permit'] and e['observation']['source']=='replay':
                holds+=int(t%200!=0)
            desired=coupled.approach(state,goal,h,reply['permit'])
            require(np.array_equal(desired,req[i]),'request changed, replay no longer applicable')
    require(stop==row['trigger_ms']+row['decision_ms'],'stop changed')
    lines(folder/'legacy_graph'/(name+'.jsonl'),summaries)
    return dict(id=row['id'],case=row['case'],first_veto=stop-row['trigger_ms'],matched_requests=len(req),
                    graph_calls=len(summaries),held_replay_ticks=holds,source_sha=sha(src/(name+'.jsonl')))


def run(folder):
    read=lambda name:json.loads((folder/(name+'.json')).read_bytes())
    layouts={s['id']:s for name in ('plan','route_plan') for s in read(name)['layouts']}
    jobs=[(folder,r,layouts[r['id']],folder/sub) for name,sub in [('results','traces'),('routes','routes')]
          for r in read(name) if r['method']=='legacy']
    (folder/'legacy_graph').mkdir()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows=list(pool.map(compare,jobs))
    print('verified',len(rows),'matched ticks',sum(r['matched_requests'] for r in rows))
    csv_write(folder/'legacy_graph.csv',rows)


if __name__=='__main__':run(Path(sys.argv[1]))
