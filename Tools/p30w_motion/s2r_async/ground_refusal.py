"""Count unstarted tasks and failed reviews in the denominator. Never award credit for an exception."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from unittest.mock import patch
import sys,json
import numpy as np
from s2r_dispatch import audit
from . import ground as g,ground_stress as stress,ground_score as s
from .ground import require,sha,load


def final_stop(stop,fault):
    fault=np.asarray(fault,dtype=int)
    require((np.diff(fault)>=0).all() and set(np.unique(fault))<={0,1},'fault must latch')
    return stop[:-1][-len(fault)-1:-1].astype(bool)&stop[:-1][-len(fault):].astype(bool)&~fault.astype(bool)


def aborted(f,spec,r):
    require(r['status']=='REVIEW' and r['effects']==['STOP','ALERT'] and r['reason']=='not_stopped'
        and not r['proposal'] and r['speed_peak']>.01 and sha(f/'启动.npz')==r['observations'],'startup')
    with np.load(f/'启动.npz') as z:
        full=z['full'];gyro=z['gyro'];gate=z['gate'];friction=z['friction']
        require(full.shape==(6400,13) and np.array_equal(full[29::40,10:13],gyro[:,2:]) and
                not gate[-1,3],'not stopped')
        q=full[-1];v=full[-1001:]
        row=dict(site=r['site'],surface=r['surface'],model=r['dynamics'],rule=r['rule'],
            label=spec['label'],reason='not_stopped',trigger=None,origin='',tasks=len(g.sim.gc.plan(spec)[1]),
            acks=0,points=0,returned=0,resume=0,review=1,review_ms=0,after_review=None,ms=0,first_hold=None,
            pass_checks=0,strict=0,ack_bad=0,resume_bad=0,veto_frames=0,eval_ms=0,
            eval_x=q[0],eval_y=q[1],eval_z=q[2],eval_deg=np.rad2deg(s.yaw(q)),mixed_at_trigger=None,
            start_error=r['error'],startup_est_mm_s=r['speed_peak']*1000,
            startup_true_mm_s=np.hypot(*v[:,7:9].T).max()*1000,startup_xyz=np.linalg.norm(v[:,10:13],axis=1).max(),
            startup_low=int((friction[-1]==.24).any()),unconsumed=0,signed_panels=0)
        return row,[],[],[]


def failure(args,f,c):
    # The stock positive-path audit raises when a normal panel is read before a rejected arrival.
    # Keep that failure visible and check the actual rejected record independently.
    dest,spec,rec=args
    base=f/c['name'];log=load(base/'review.json')
    review=next(v for v in log['events'] if v['status']=='REVIEW')
    t=review['ms']
    fit=next(v['result'] for v in log['geometry'] if v['ms']==t)
    require(not fit['allow'] and not fit['safe_to_continue'] and fit['reason']=='outside_arrival'
        and (fit['error_deg']+fit['yaw_pad_deg']>5 or fit['error_m']+fit['position_pad_m']>.08),'location')
    events=[json.loads(line) for line in (f/'panel.jsonl').read_text().splitlines()][1:]
    dangling=[a for a in events if a['kind']=='normal'
         and not any(b['action']==a['action'] and b['kind']=='consumed' for b in events)]
    if dangling:
        require(len(dangling)==1 and dangling[0]==events[-1] and events[-1]['action']==review['action_id']
            and events[-1]['step']==review['index']==c['acks'] and events[-1]['ms']<=t and
            not any(a['id']==review['action_id'] for a in log['replies']),'rejected panel')
    with np.load(base/'trace.npz') as z,np.load(f/'evidence.npz') as e:
        ob=z['observations'];gate=e['gate'];gyro=e['gyro']
        rolling=np.r_[np.zeros(25,bool),np.lib.stride_tricks.sliding_window_view(np.linalg.norm(
                gyro[:,2:],axis=1),26).max(1)<=.05]
        raw=gate[:,1].astype(bool)
        stop=raw&rolling if rec['rule']=='xyz' else raw
        require(np.array_equal(rolling,gate[:,2]) and np.array_equal(stop,gate[:,3]) and
                np.array_equal(final_stop(stop,ob[:,18]),ob[:,6]) and
                np.array_equal(ob[:,18],ob[:,0]>=t),'rejected on this exact tick')
    findings=[]
    def note(value,reason):
        if not value:findings.append(reason)
    # Only for failed records. Any other unexpected finding still aborts the audit.
    with patch.object(audit,'require',note),patch.object(s,'require',note):
        result=s.analyze(args)
    row=result[0]
    require(findings==(['panel binding'] if dangling else [])+['safety stack']
            and row['review_ms']==t and not row['after_review'] and not row['strict'] and
            not row['pass_checks'] and not row['returned'],'failed trial accounting')
    row.update(findings=','.join(findings),unconsumed=len(dangling),signed_panels=row['points']-len(dangling),
        geo_deg=fit['error_deg'],geo_pad_deg=fit['yaw_pad_deg'],geo_mm=1000*fit['error_m'],
        geo_pad_mm=1000*fit['position_pad_m'])
    return result


def assess(args):
    dest,spec,r=args
    f=dest/r['surface']/r['rule']/(r['site']+'_'+r['dynamics']+'_hybrid_normal')
    if r.get('error'):
        parent=f if r['surface']=='SDW' else dest/'启动复核'/f.relative_to(dest)
        return aborted(parent,spec,r)
    c=load(f/'case.json')
    if c['end']=='geometry_outside_arrival':return failure(args,f,c)
    result=s.analyze(args)
    result[0].update(unconsumed=0,signed_panels=result[0]['points'])
    return result


def run(dest,extra):
    scenes=g.verify(dest)
    diagnostic=load((dest if extra else dest/'启动复核')/'诊断.json')
    group={(v['site'],v['surface'],v['dynamics'],v['rule']):v for v in diagnostic}
    jobs=[]
    for site,surface,model,rule in g.matrix(scenes):
        key=(site,surface,model,rule)
        f=dest/surface/rule/(site+'_'+model+'_hybrid_normal')
        r=group[key] if key in group else load(f/'物理.json')
        require((r['site'],r['surface'],r['dynamics'],r['rule'])==key,'matrix')
        jobs.append((dest,scenes[site],r))
    with ProcessPoolExecutor(8) as pool:data=list(pool.map(assess,jobs))
    rows=[r[0] for r in data]
    columns=dict.fromkeys(k for row in rows for k in row)
    tables=[[{**columns,**r} for r in rows]]+[[v for r in data for v in r[k]] for k in range(1,4)]+[s.paired(data)]
    for label,table in zip(['任务','回执','恢复','三轴附加拒绝','对照'],tables,strict=True):
        if table:s.csv_out(dest/(label+'.csv'),table)
        print(label,len(table))
    for key in g.SURF:
        for rule in g.VARIANTS:
            a=[x for x in rows if x['surface']==key and x['rule']==rule]
            print(key,rule,[sum(p[v] for p in a) for v in ('acks','pass_checks','strict','ack_bad','resume_bad')])
    g.sim.write(dest/'核验.json',dict(source={p.name:sha(p) for p in Path(__file__).parent.glob('ground*.py')},
           outputs={f.name:sha(f) for f in dest.glob('*.csv')}))


if __name__=='__main__':
    g.d.offline()
    dest=Path(sys.argv[1])
    run(dest,False)
    with stress.experiment():run(dest/'横穿压力',True)
