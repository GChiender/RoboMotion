"""D1-only identification, then a frozen full D12 and cross-session C184 replay."""
from concurrent.futures import ProcessPoolExecutor
import json
import sys
from pathlib import Path

import numpy as np
from s2r_still.real import sha,table,save
from .drive_math import select,GRID,SCORE
from .drive_stream import rollout,HERE,real,sim,previous,fingerprint,require

PLAN='319a04fc7c1ababc6530c64f7def7acd0bceda584a18fa8fcd951435eefe0167'
PINS={'foresight/contact':'c4c514cf8631b66926fa3107b0da74d596431ecbb71998299610365e885c427a',
      'unseen/cadence':'ba0faa687d9e37044b98f371ed6f29d8ca6aae60e5e5b916c7fea346ee6c4af0'}


def pins():
    for folder,digest in PINS.items():
        p=real.ROOT/('unit_tests/task_p30w_s2r_'+folder)/'SHA256SUMS'
        require(sha(p)==digest,folder)
        for line in p.read_text().splitlines():
            h,f=line.split('  ',1)
            require(sha(real.ROOT/f)==h,f)
    previous.check()
    require(sha(HERE/'plan.md')==PLAN,'plan')
    files=[*sorted(Path(__file__).parent.glob('drive*.py')),Path(sim.__file__),Path(previous.turn_score.__file__)]
    return dict(urdf=real.SHA,device=False,independent=False,prior=PINS,plan=PLAN,
                files={p.name:sha(p) for p in files})


def prefix(z,tr,n):
    return fingerprint(z['history'][:40*n],z['mit'][:2*n],tr.normal[:40*n],tr.moment[:40*n])


def execute(job):
    key,arm,mm,n=job
    r,a,windows,z,tr,latest=rollout(key,arm,mm)
    bins=tr.check()
    branch='off' if arm=='base' and key=='D1' else arm
    whole,axes,segments=previous.score(key,branch,a,r,windows,z,dict(mm=mm,latest_ns=latest,
        steps=tr.k,prefix_sha=prefix(z,tr,n or len(a['t'])) if key!='C184' else None,
        load_sha=fingerprint(tr.normal),torque_sha=fingerprint(tr.moment),
        loss_J=sum(b['dissipated_J'] for b in bins),torque_max=max(b['max_abs_torque'] for b in bins)))
    for row in axes+segments+[whole]:
        row.update(arm=arm,mm=mm)
    for b in bins:
        b.update(arm=arm,mm=mm,sequence=key)
    print(key,arm,mm,'checked',tr.k,flush=True)
    return whole,axes,segments,bins


def tables(path,outputs,training):
    name='标定' if training else ''
    for j,file in enumerate(['全程','逐轴','持续','负载']):
        rows=[x[0] for x in outputs] if j==0 else sum([x[j] for x in outputs],[])
        table(path/(name+file+'.csv'),rows)
    rows=[x[0] for x in outputs]
    for seq in {r['sequence'] for r in rows}:
        for k in ['sensor_sha','se2_sha','latest_ns','observations','start_ns','end_ns']:
            require(len({r[k] for r in rows if r['sequence']==seq})==1,k)


def run(dest):
    frozen=pins()
    with ProcessPoolExecutor(3) as pool:
        train=list(pool.map(execute,[('D1','base' if d==0. else 'local',d,None) for d in GRID]))
    rows=[x[0] for x in train]
    winner,scores=select(rows)
    tables(dest,train,True)
    summary=dest/'冻结.json'
    save(summary,dict(**frozen,train='D1',start_ns=rows[0]['start_ns'],end_ns=rows[0]['end_ns'],
        grid_mm=GRID,score=SCORE,relative=scores,selected_mm=winner,n=rows[0]['observations']+1,
        data={p.name:sha(p) for p in sorted(dest.glob('标定*.csv'))}))
    lock=json.loads(summary.read_text())
    require(lock['selected_mm']==winner and pins()==frozen,'lock')
    jobs=[(seq,arm,0. if arm=='base' else lock['selected_mm'],lock['n'])
          for seq in ('D12','C184') for arm in ('base','local','equal','mirror')]
    with ProcessPoolExecutor(3) as pool:
        runs=list(pool.map(execute,jobs))
    checks={arm:[] for arm in ('local','equal','mirror')}
    for ref,group in [(runs[0],runs[1:4]),(runs[4],runs[5:8])]:
        for whole,axes,segments,bins in group:
            key=whole['sequence']
            failures=checks[whole['arm']]
            failures.extend(key+':'+k for k in SCORE if whole[k]>ref[0][k])
            if whole['first30_ms'] is not None:
                failures.append(key+':tilt30')
            for trial,reference in zip(segments,ref[2],strict=True):
                require(trial['event']==reference['event'],'segment')
                if trial['rr_rmse']>reference['rr_rmse']:
                    failures.append(trial['event']+':RR')
    for j in [0,1]:
        current=runs[j][0]
        row,=[r for r in rows if r['mm']==current['mm']]
        require(current['prefix_sha']==row['prefix_sha'],'D12 prefix')
    tables(dest,runs,False)
    require(pins()==frozen,'version drift')
    save(dest/'复核.json',dict(lock=sha(summary),rollouts=len(runs),failures=checks,
        steps=sum(v[0]['steps'] for v in train+runs),matched_prefixes=['base','local'],
        rows={p.name:sha(p) for p in sorted(dest.glob('*.csv'))}))
    print('locked',winner,flush=True)


if __name__=='__main__':
    run(Path(sys.argv[1]))
