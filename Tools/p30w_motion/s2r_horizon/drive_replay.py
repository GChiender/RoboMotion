"""Retrospective board MIT replay. Full future command trace is intentionally available here only."""
from pathlib import Path
from unittest.mock import patch
import hashlib,sys
import numpy as np
from .drive_run import c,source,locked,configure,strict,MODES,drive,old,WORK
from . import drive_tape as tape


def run(job):
    inputs,folder,row,par,dest,verify=job
    ref,raw,b,order=source(inputs,folder,row)
    tag=row['segment']
    resets=[c.s.Reset()for _ in MODES]
    target=raw['target'][:,order,:6]
    t=raw['target_board_ns']
    starts=ref['start']
    out=dest/(tag+'_mit.npz')
    series=[]
    if verify:
        with np.load(out)as f:archived=dict(f)
    with old.model(par,tag[0],[]):
        old_predict=c.predict

        def predict(*args):
            name=args[-2]
            d=drive.delays(name)
            idx=tape.ids(t,at,d,400)
            applied=target[idx,np.arange(16)]
            c.require(np.isfinite(applied).all(),'target finite')
            stream.append(hashlib.sha256(np.ascontiguousarray(applied).tobytes()).hexdigest())
            i=0
            def commands(*unused):
                nonlocal i
                i+=1
                return applied[i-1]
            base='history' if 'history'in name else 'full'
            with patch.object(c.s.e,'held',commands):
                z=old_predict(*args[:-2],base,args[-1])
            c.require(i==400,'duration')
            return z

        with patch.object(c,'NAMES',MODES),patch.object(c,'predict',predict):
            for j in (reversed(range(len(starts))) if verify else range(len(starts))):
                at=int(starts[j])
                stream=[]
                v=c.closed(strict(raw,at),at,int(b['edges'][0,0]),order,int(b['board'].searchsorted(at)),resets,ref['R'])
                np.testing.assert_array_equal(v['sim'][[0,4],0],ref['sim'][j,[1,3],0])
                c.require(stream[0]==stream[4] and stream[3]==stream[5],'identical inputs across initial states')
                z=dict(start=at,sim=v['sim'],normal=v['aux'][:,:40,:,0].mean(1),actuation=np.array(stream))
                if verify:
                    for key,val in z.items():np.testing.assert_array_equal(archived[key][j],val)
                else:series.append(z)
    if verify:
        print('match',tag,len(starts))
        return len(starts)*len(MODES)
    with out.open('xb')as f:
        np.savez_compressed(f,**{k:np.stack([x[k]for x in series])for k in series[0]},models=MODES)
    return dict(segment=tag,source=row['source'],n=len(starts),file=out.name,sha256=c.sha(out))


def main(inputs,base,prior,dest,stage):
    config=locked(inputs,base,prior)
    c.require(config==c.load(dest/'冻结.json') and stage in ('开发','复验','verify'),'lock')
    par=c.load(base.parent/'坡度辨识01/冻结.json')['estimate']
    code={f.name:c.sha(f) for f in [Path(__file__),Path(tape.__file__),WORK/'replay.md']}
    if stage=='开发':c.write(dest/'回放冻结.json',code)
    else:c.require(code==c.load(dest/'回放冻结.json'),'source')
    jobs=[(inputs,prior/s,row,par,dest,stage=='verify')
        for s in (['开发','复验']if stage=='verify'else [stage]) for row in c.read(prior/s/'轨迹.csv')]
    with c.ProcessPoolExecutor(max_workers=4,initializer=configure)as pool:
        rows=list(pool.map(run,jobs))
    if stage=='verify':
        c.require(sum(rows)==1980,'count')
        print('verified',sum(rows))
    else:
        c.csv_out(dest/(stage+'回放.csv'),rows)
        print(stage,sum(r['n']for r in rows))


if __name__=='__main__':
    *files,stage=sys.argv[1:]
    *inputs,baseline,prior,dest=map(Path,files)
    main(tuple(inputs),baseline,prior,dest,stage)
