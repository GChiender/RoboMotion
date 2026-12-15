"""Generate and freeze event, level and alert timings for the previous dataset."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from s2r_margin import timing_source as ts, timing_explore as old
from s2r_margin.timing_source import (read_verified,truth,designs,offline,require,table,
                            np,dump,M,f,json,sys,VIS)
from .eye_stream import make_stream,side_inputs,run,MODES,LABELS,MUTE

PRIOR=VIS/'双向预测01'
LOCK='5071c504eb742554d9f0d5d7597a1a27835b66d87facbaee56c187c947483620'
PLAN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_frontier/eye/plan.md'
BASE='parallel_intent'


def provenance():
    require(f.digest(PRIOR/'SHA256SUMS')==LOCK,'old run')
    for row in (PRIOR/'SHA256SUMS').read_text().splitlines():
        h,p=row.split('  ',1);require(f.digest(PRIOR/p)==h,'old file')
    require(ts.files()==json.loads((PRIOR/'冻结.json').read_text())['files'],'source changed')
    latest=json.loads((PRIOR/'探索.json').read_text())
    for name,h in latest['files'].items():
        folder=ts.PLAN.parent if name.endswith('.md') else Path(ts.__file__).parent
        require(f.digest(folder/name)==h,'old methods changed')
    require(latest['codes']==LABELS[:len(latest['codes'])],'codes')
    return dict(telemetry=f.NPZ,flow=ts.INPUT_SHA,prior=LOCK,python=sys.version,numpy=np.__version__,
        files={p.name:f.digest(p) for p in [PLAN,*sorted(Path(__file__).parent.glob('eye_*.py'))]},
        columns=['reason','event'],labels=LABELS,methods=[BASE,*MODES],
        split='same-session post-hoc replay',permission=False)


def cases(data):
    for i,s in enumerate(designs(data)):
        group='clean' if i==0 else ('target' if s[2] else 'resume')
        yield group,s
    for k,(a,b) in enumerate(truth(data)[3],1):
        if b!=data[-1]:
            for key in ['drop_common_fresh','mute_restart12','mute_replay_imu','mute_common_fresh',*MUTE]:
                yield 'resume',(key,k,0,b)


def work(item):
    d,group,spec=item
    kind,k,seq,base=spec
    name=f'{kind}_{k}'
    now,ref,intent,events=truth(d)
    matrices={};stats=[];timings=[]
    ordinary=make_stream(d,spec,[])
    guarded=make_stream(d,spec,side_inputs(d))
    cap=base+125*M if base else events[0][0]+150*M
    for mode in (BASE,*MODES):
        stream=guarded if mode in ('guard','watch') else ordinary
        def play(grid,observations):
            if mode==BASE:return old.run(grid,observations,True)
            return run(grid,observations,mode)
        mat=np.empty((len(now),2),np.uint8)
        for phase in range(20):
            mat[phase::20]=play(now[phase::20].tolist(),stream)
        # Cross-check the entire original decision grid, not just the counts.
        if mode==BASE and kind!='mute_noise':
            h=f'mute_common_fresh_{k}' if kind in MUTE else name
            with np.load(PRIOR/dataset(d)/'探索/各拍.npz') as z:
                np.testing.assert_array_equal(z[mode+'_'+h],mat)
        for offset,i in [(0,0),(650,13)]:
            end=cap+offset*M
            q=np.flatnonzero(now<=end)[i::20]
            np.testing.assert_array_equal(mat[q],play(now[q].tolist(),[v for v in stream if v[0]<=end]))
        matrices[mode+'_'+name]=mat
        stat,lat=old.score(name,mode,mat,now,ref,intent,events)
        stats.append(dict(**stat,group=group,affected=k,seq=seq,base=base,prefix_ns=cap))
        timings+=lat
    return matrices,stats,timings


def dataset(d):
    return 'D1' if d[2][0].p.seq[0]<4800 else 'D2'


def process(root):
    here=provenance()
    root.mkdir()
    dump(root/'冻结.json',here)
    for batch in ('D1','D2'):
        data=read_verified(batch)
        require(dataset(data)==batch,'batch')
        now,ref,intent,events=truth(data)
        matrices=dict(host=now,reference=ref,intention=intent)
        stats=[];timings=[]
        with ProcessPoolExecutor(max_workers=2) as pool:
            for mat,s,l in pool.map(work,[(data,g,q) for g,q in cases(data)]):
                matrices.update(mat);stats+=s;timings+=l
        out=root/batch
        out.mkdir()
        table(out/'汇总.csv',stats)
        table(out/'事件.csv',timings)
        np.savez_compressed(out/'各拍.npz',**matrices)
        print(batch,len(stats),'cases by method',len(timings),'event phases',flush=True)
    require(here==provenance(),'run changed')


if __name__=='__main__':
    offline()
    process(Path(sys.argv[1]))
