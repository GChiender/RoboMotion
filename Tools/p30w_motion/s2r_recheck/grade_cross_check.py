"""Independent fixed-exposure position, stop, contact and receipt audit."""
from pathlib import Path
import json,sys
from unittest.mock import patch
import numpy as np
from .grade_check import assess,export
from .grade_cross import EXTRA,FROZEN,PRIOR,TERRAINS,gate,unseen,sha,require,write


def person(mark):
    angle=mark['heading']
    along=np.array([np.cos(angle),np.sin(angle)])
    perp=np.array([-along[1],along[0]])
    return mark['xy']+1.16*along+((np.arange(1,111)*.02-1.1)*.85)[:,None]*perp


def same(before,now,base):
    # Simulated control, receipt logic and dynamics must remain bit-identical whenever the crossing is unchanged.
    if base:
        assert before.with_suffix('.json').read_bytes()==now.with_suffix('.json').read_bytes()
    else:
        # The fixed world path changes only the scalar gap when onset is unchanged.
        documents=[json.loads(a.with_suffix('.json').read_text()) for a in (before,now)]
        for item in documents: item['result'].pop('min_person_gap_m')
        assert documents[0]==documents[1]
    for ext in ('.npz','.contact.npz'):
        with np.load(before.with_suffix(ext)) as orig,np.load(now.with_suffix(ext)) as check:
            assert set(orig.files)==set(check.files)
            for k in orig.files:np.testing.assert_array_equal(orig[k],check[k])


def check_one(reference,speeds,root,scene,entry,mark):
    sid,terrain,case=entry['id'],entry['terrain'],entry['case']
    with patch.dict(EXTRA,{case:EXTRA[terrain]}):
        row,replies,contact=assess(root,root,entry,scene,160)
    path=root/case/sid
    src=reference/'加长预热'/terrain/sid
    old=speeds/case/sid if entry['speed']!=200 else src
    orig=json.loads(old.with_suffix('.json').read_text())['result']
    doc=json.loads(path.with_suffix('.json').read_text())
    events=doc['events']
    original=orig['trigger_ms']
    trigger=mark['at_ms']
    assert trigger==doc['result']['trigger_ms']
    if original==trigger:same(old,path,entry['speed']==200)
    assert [e['ms'] for e in events if e['truth']]==list(range(trigger,trigger+2200,200))
    with np.load(path.with_suffix('.npz')) as z:
        p=z['plant']
        cmd=z['command']
        requested=z['requested']
        warm=z['warm_rates']
    i=trigger//20
    event=events[trigger//200]
    assert event['requested']==0 and not requested[i:i+110].any()
    target=doc['tasks'][event['requested']]
    loc=p[i-1,:2]
    speed=float(np.hypot(*p[i-1,7:9]))
    remaining=float(np.linalg.norm(loc-target[1]))
    qualified=gate(speed,remaining,target[3])
    assert requested[:,0].max()<=entry['speed']/1000.+1e-9
    if entry['speed']==200:assert qualified
    now=p[i:i+110,:2]
    path_xy=person(mark)
    gap=np.linalg.norm(path_xy-now,axis=1)-.826
    assert len(gap)==110 and abs(gap.min()-row['person_gap_m'])<1.e-10
    rates=np.vstack((warm,np.column_stack((np.hypot(*p[:,7:9].T),abs(p[:,12])))))
    windows={}
    for e in events:
        k=e['ms']//20+80
        sp,omega=rates[k-25:k].max(0)
        require(e['stop']==bool(sp<=.01 and omega<=.05),'window truth')
        windows[e['ms']]=(float(sp),float(omega))
    first=next(e for e in events if e['ms']>=trigger and e['stop'])
    assert first['ms']-trigger==row['stop_ms']
    stop=p[first['ms']//20-1,:2]
    assert abs(np.linalg.norm(stop-loc)-row['stop_m'])<1.e-12
    assert not cmd[i+10:first['ms']//20].any()
    post=next((e for e in events if e['ms']>first['ms'] and not e['stop'] and
               not e['permit'] and e['ms']<=trigger+4200),None)
    row.update(case=case,terrain=terrain,cap_mm_s=entry['speed'],trigger_ms=trigger,
        prior_trigger_ms=original,identical=int(original==trigger),admissible=int(qualified),
        qualified_pass=int(row['grade_pass'] and qualified),speed_mm_s=speed*1000,remaining_m=remaining,
        trigger_x=float(loc[0]),trigger_y=float(loc[1]),xy_delta_mm=float(np.linalg.norm(loc-mark['xy'])*1000),
        closest_ms=trigger+20+20*int(gap.argmin()),stop_mm=1000*row['stop_m'],
        deadline_mm_s=1000*windows[trigger+2200][0],second_movement_ms=post['ms'] if post else None,
        clear_mm_s=1000*windows[trigger+4200][0] if trigger+4200 in windows else None)
    for r in replies:r['case']=case
    trace=[dict(case=case,layout=sid,ms=trigger+20*(j+1),person_x=x,person_y=y,
                robot_x=now[j,0],robot_y=now[j,1],gap_m=gap[j]) for j,(x,y) in enumerate(path_xy)]
    return row,replies,trace


def run(reference,speeds,root):
    plan=json.loads((root/'plan.json').read_text())
    recipe=json.loads((speeds/'frozen.json').read_text())['best']
    assert sha(reference/'SHA256SUMS')==plan['original']==PRIOR
    assert sha(speeds/'frozen.json')==plan['frozen']==FROZEN
    assert sha(Path(__file__).with_name('grade_cross.py'))==plan['script']
    jobs=json.loads((root/'runs.json').read_text())
    pairs=[];records=[];replies=[];poses=[]
    assert len(jobs)==32
    for key in TERRAINS:
        cap=recipe['up' if key.startswith('up') else 'down']['speed']
        for s in unseen()[2:]:
            sid=s['id']
            inputs=[entry for entry in jobs if entry['terrain']==key and entry['id']==sid]
            assert [entry['speed'] for entry in inputs]==[200,cap]
            pair=[]
            for entry in inputs:
                row,rc,trace=check_one(reference,speeds,root,s,entry,plan['schedule'][key+'_'+sid])
                records.append(row);replies.extend(rc);poses.extend(trace);pair.append(row)
            a,b=pair
            assert a['admissible'] and a['xy_delta_mm']==0
            match=int(b['admissible'])
            impact=('不可比' if not match else {(1,1):'保持通过',(0,0):'仍失败',(1,0):'退化',(0,1):'新增通过'}[(a['grade_pass'],b['grade_pass'])])
            record=dict(terrain=key,layout=sid,candidate_cap=cap,eligible=match,change=impact,
                        xy_delta_mm=b['xy_delta_mm'])
            for row,title in zip(pair,['base','new']):
                for field in ('trigger_ms','speed_mm_s','stop_ms','stop_mm','person_gap_m','grade_pass','reason',
                        'review_ms','review_mm_s','resume_ms','clear_mm_s','second_movement_ms','accepted','receipts',
                        'max_accepted_mm','max_accepted_deg','trace'):
                    record[title+'_'+field]=row[field]
            print(key,sid,impact,round(b['speed_mm_s'],3),a['stop_ms'],b['stop_ms'],a['grade_pass'],b['grade_pass'],flush=True)
            pairs.append(record)
    assert len(poses)==3520
    folder=root/'核验'
    folder.mkdir()
    for filename,rows in [('逐圈',records),('逐对',pairs),('逐回执',replies),('横穿轨迹',poses)]:
        export(folder/(filename+'.csv'),rows)
    summary=dict(script=sha(Path(__file__)),n=len(records),
       match=sum(r['eligible'] for r in pairs),
       old=sum(r['base_grade_pass'] for r in pairs if r['eligible']),
       new=sum(r['new_grade_pass'] for r in pairs if r['eligible']),
       closest=min(r['person_gap_m'] for r in records),
       **{k:sum(r[k] for r in records) for k in ('steps','events','accepted','receipts','rejected','identical',
           'false_accept','false_reject','complete','grade_pass')})
    write(folder/'汇总.json',summary)
    print(summary)


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
