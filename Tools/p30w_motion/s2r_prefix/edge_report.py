"""Cross-check both simulation paths and record a single set of event denominators."""
import csv,sys
from pathlib import Path
from collections import Counter
import numpy as np
import joint_response as jr
from s2r_clock.edge import C,D,table,write,need
from s2r_coasting.change_roll import LOCK,sha
from .edge_roll import HERE,PIN,base
from .edge_horizon import SEALS,AGES
from .edge_score import run,get,event,aligned,detail


def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def tally(out):
    events,probes,pairs=run(out)
    rows=read(out/'起点.csv')
    need(len(rows)==len({(x['turn'],x['joint'],x['arm'],x['age']) for x in rows})==768,'horizon')
    summary=[]
    full=[]
    for turn in C+D:
        real=get(out/f'{turn}_real.npz')
        sim=get(out/f'{turn}_full.npz')
        w=aligned(real,sim,'free')
        r=real['target_send_ns'].searchsorted(int(real['at']))
        j=w['target_send_ns'].searchsorted(int(w['at']))
        for k,record in enumerate(jr.estimate_response(w,event(w))['joints']):
            n=record['joint']
            line=detail(w,k,record['real'],turn,'full')
            filtered=[a for a in rows if a['turn']==turn and a['joint']==n and a['arm']=='full']
            need(len(filtered)==3 and all(a['free_reason']==line['reason'] for a in filtered),'full scores')
            line['same']=np.array_equal(real['target'][r-1:r+1,k],w['target'][j-1:j+1,k])
            full.append(line)
    for n in real['joint_names']:
        def observed(src):
            data=full if src=='full' else events
            return {x['turn'] for x in data if x['source']==src and x['joint']==n and
                    x['status']=='estimated' and x['channel']=='dq'}
        measured=observed('real')
        before=observed('free')
        after=observed('full')
        typical=[r for r in pairs if r['joint']==n]
        count=dict(joint=n,windows=len(typical),real_dq=len(measured),sr9_free_dq=len(before),
            full_free_dq=len(after),shared_sr9_dq=len(measured&before),shared_full_dq=len(measured&after),
            shared_full_dq_same_command=sum(r['joint']==n and r['turn'] in measured&after and r['same'] for r in full),
            sr9_before=sum(r['joint']==n and r['source']=='free' and r['reason']=='before' for r in events),
            full_before=sum(r['joint']==n and r['reason']=='before' for r in full),
            independent=sum(r['independent'] for r in typical))
        for arm in ['sr9','full']:
            common=set(C+D)
            robust=set(C+D)
            for age in AGES:
                ss=[r for r in rows if r['arm']==arm and int(r['age'])==age and r['joint']==n]
                need(len(ss)==8,'complete axis')
                ok={r['turn'] for r in ss if r['reason']=='paired'}
                strict={r['turn'] for r in ss if r['interval_4ms']=='True'}
                need(strict<=ok,'interval screening')
                common&=ok
                robust&=strict
                count[f'{arm}_pairs_{age}']=len(ok)
                count[f'{arm}_passes_{age}']=len(strict)
                if arm=='sr9' and age==100:
                    for item in ss:
                        same,=[r for r in typical if r['turn']==item['turn']]
                        need(same['reason']==item['reason'] and str(same.get('interval_4ms',''))==item['interval_4ms'],'main comparison')
            count[arm+'_all_pairs']=len(common)
            count[arm+'_all_pass']=len(robust)
        summary.append(count)
    totals={k:sum(v[k] for v in summary) for k in summary[0] if k!='joint'}
    need(totals['windows']==128 and totals['independent']==0 and totals['real_dq']==21,'raw total')
    table(out/'逐轴.csv',summary)
    nums=[]
    for arm in ['sr9','full']:
        for age in AGES:
            a=[v for v in rows if v['arm']==arm and v['age']==str(age)]
            ids=[r for r in a if r['reason']=='paired']
            pts=sum(r['point_4ms']=='True' for r in ids)
            good=[r for r in ids if r['interval_4ms']=='True']
            nums.append(dict(arm=arm,age=age,pairs=len(ids),points=pts,intervals=len(good),
                             passed=[r['turn']+'-'+r['joint'][:2] for r in good]))
    values=[p for p in pairs if p['reason']=='paired']
    use=[r for r in probes if r['source']=='tape' and r['status']=='estimated']
    need(len(use)==len(values)==9 and all(x['independent']==0 for x in pairs),'pair count')
    need(all(x['simultaneous']==16 for x in events),'shared motion')
    need(all(x['previous_fields']==('effort' if x['group']=='wheel' else 'position')
             for x in events if x['reason']=='before'),'prior mechanism')
    # Preserve both directions of every contrast. A sustained backward motion is not an onset.
    return dict(totals=totals,ages=nums,
                tape_without=sum(r['without_ms'] is not None for r in use),
                tape_without_back=sum(r['without_back_ms'] is not None for r in use),
                tape_isolated=sum(r['isolated_ms'] is not None for r in use),
                tape_own=sum(r['own_ms'] is not None for r in use)),values


def make(out):
    summary,values=tally(out)
    code=Path(__file__).parent
    digests={p.name:sha(p) for p in sorted(out.iterdir()) if p.suffix in ('.npz','.csv')}
    need(len(digests)==77,'72 arrays and five tables')
    inputs=[base.D/'备份/全场母源.npz',*[base.INPUT/(base.FILES[k]+'.npz') for k in C]]
    pins={p.name:sha(p) for p in [*sorted(code.glob('edge*.py')),HERE/'plan.md',
                code/'run.py',code/'past.py',code/'initial.py',Path(jr.__file__),
                code.parent/'s2r_cycle/edge_audit.py',code.parent/'s2r_coasting/brake_sim.py']}
    write(out/'回执.json',dict(device='P30W-C0-HW0D3',scope='offline',authorized=False,held_out=False,**summary,
        calibration='SR9',previous_summary=PIN,parent=SEALS,archive=LOCK,sha=digests,code=pins,
        sources={str(p):base.PINS[p] for p in inputs}))
    print(summary)


if __name__=='__main__':make(Path(sys.argv[1]))
