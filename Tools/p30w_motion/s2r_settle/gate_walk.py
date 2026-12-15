"""Every queued action and synthetic receipt challenged on every mapped route."""
from .gate_sweep import dc,local,faulty,FAULTS,require,closing,ProcessPoolExecutor,write,Path,sys,json,csv

def run(job):
    site,counts,mode=job
    chosen='local_timeout' if mode=='hybrid' else 'normal'
    with dc.dispatch.tracing_context(enabled=False),closing(dc.dispatch.Dispatch('walk-'+site+'-'+mode,':memory:',counts)) as d:
        g=d._graph
        def tick(ms,why,expected,cursor,fb=None):
            obs=local(faulty(site,ms,why),site,ms)
            obs.update(robot='P30W',event_id=f't{ms}',kind='obstacle' if obs['occupied'] else 'corridor',
              t_ms=ms,fresh=True,pose_ok=True,depth_ok=True,connected=True,estop=False,stopped=True)
            models=dc.providers(mode,chosen,g.key,d.steps) if ms==0 else []
            data=dict(obs=obs,models=models)
            if fb:data['feedback']=dict(robot='P30W',action_id=fb,success=True,stopped=True,error_m=.02,error_deg=1.)
            z=g.step(data)
            state=json.loads(g.db.execute('select state from sessions where mission=?',(g.key,)).fetchone()[0])
            require(z['status']==expected and state['cursor']==cursor and state['queue']==d.steps[cursor:],'clock or route')
            require(('EXECUTE' in z['effects'])==(expected=='ACCEPTED'),'unexpected execute')
            if expected=='HOLD':
                require('STOP' in z['effects'] and 'RESUME' not in z['effects'],'stop')
            if ms:require('model' not in z,'cached route')
            return z,bool(state.get('pending_fb'))
        first=tick(0,'valid','QUEUED',0)[0]
        attempts=[a['status'] for a in first['model']['attempts']]
        require(first['model']['selected']=='gpt_script' and attempts==(['TIMEOUT','OK'] if mode=='hybrid' else ['OK']),'fallback')
        t=0;rows=[]
        for i,action in enumerate(d.steps):
            entry=dict(site=site,mode=mode,index=i,skill=action['skill'],provider='gpt_script',attempts='|'.join(attempts))
            for k,event in enumerate(('start','receipt')):
                reason=FAULTS[(i+3*k+int(site[1:]))%len(FAULTS)]
                t+=200
                fb=f'{g.key}:0:{i}' if k else None
                z,pending=tick(t,reason,'HOLD',i,fb)
                entry[event+'_ms']=t;entry[event+'_fault']=reason;entry[event+'_status']=z['status']
                require(pending==bool(k),'receipt storage')
                for _ in range(10):
                    t+=200
                    require(tick(t,'valid','HOLD',i)[1]==bool(k),'premature release')
                t+=200
                outcome='ACCEPTED' if not k else ('COMPLETED' if i+1==len(d.steps) else 'STEP_DONE')
                z,pending=tick(t,'valid',outcome,i+k)
                require(not pending,'pending receipt leaked')
                if k:require(z['feedback']['action_id']==fb,'different receipt')
                else:require(z['action']==action and z['action_id']==f'{g.key}:0:{i}','different start')
                entry[event+'_confirmed_ms']=t;entry[event+'_after']=z['status']
            rows.append(entry)
        return rows

def main(dest):
    with (dest/'routes.csv').open(encoding='utf-8-sig') as f:routes=list(csv.DictReader(f))
    jobs=[(v['site'],list(map(int,v['legs'].split('|'))),m) for v in routes for m in dc.MODES]
    with ProcessPoolExecutor(max_workers=3) as pool:
        rows=[r for runs in pool.map(run,jobs) for r in runs]
    require(len(rows)==2*sum(int(v['steps']) for v in routes),'missing actions')
    write(dest/'walk.csv',rows)
    print('routes',len(jobs),'actions',len(rows),'challenges',2*len(rows),'ticks',24*len(rows)+len(jobs))
if __name__=='__main__':main(Path(sys.argv[1]))
