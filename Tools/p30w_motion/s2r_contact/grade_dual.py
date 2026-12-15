"""Freeze one gain on the worst of two simulation hypotheses. No adaptive switching."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
from . import grade as g
from . import grade_transfer as t
from .grade_transfer_check import ARCHIVE,verify,read,write,sha,require,ROOT,gc

PLAN=ROOT/'unit_tests/task_p30w_s2r_contact/grade/dual/plan.md'
TRANSFER='7e8dfc175ee418f97e5c02445dfa0215cc586b5d531107cc03c58d85392c8cc8'
GRID=(6,8,10)


def pick(stats):
    return max(stats,key=lambda r:(min(r['sr9'],r['fit1']),-r['peak_Nm'],-r['kd']))['kd']


def stats(rows):
    table=[]
    for kd in GRID:
        v=[r for r in rows if r['kd']==kd]
        require(len(v)==16 and sum(r['admissible'] for r in v)==16,'invalid fitting excitation')
        table.append(dict(kd=kd,peak_Nm=max(r['max_brake_Nm'] for r in v),
           **{m:sum(r['strict'] for r in v if r['model_name']==m) for m in ['sr9','fit1']}))
    return table


def sr9_job(args):
    folder,s,e,k,src=args
    return g.worker((s,e['terrain'],200,k,folder,src/'地形复核01',src/'同刻横穿01',e['mark']))


def gather(folder,entries,scenes,model):
    records=[]
    for entry in entries:
        row,*_=verify(folder,entry,scenes[entry['id']],model=='fit1')
        row.update(model_name=model)
        records.append(row)
    return records


def run(fit,src,root):
    base,variant=src/'制动辨识01',src/'制动外推01'
    require(sha(fit)==t.SOURCE and read(fit)['models']['fit1']==t.PARAM,'model change')
    require(sha(base/'SHA256SUMS')==ARCHIVE and sha(variant/'SHA256SUMS')==TRANSFER,'previous package')
    require(sha(base/'frozen.json')==t.FROZEN,'SR9 training')
    ref=read(base/'frozen.json')
    original=[e for e in ref['fit'] if e['kd'] in GRID]
    scenes={s['id']:s for s in gc.unseen()}
    root.mkdir()
    code=[Path(__file__),Path(t.__file__),Path(__file__).with_name('grade_transfer_check.py'),PLAN]
    write(root/'plan.json',dict(sr9=ARCHIVE,fit1=TRANSFER,model=t.SOURCE,grid=GRID,
            scripts={f.relative_to(ROOT).as_posix():sha(f) for f in code},train=list(scenes)[:2],
            check=list(scenes)[2:],rule='max worst-model passes, then min sampled peak brake torque, then lower gain'))
    with ProcessPoolExecutor(max_workers=8) as pool:
        stage=root/'fit1_train'
        for e in original:(stage/e['case']).mkdir(exist_ok=True,parents=True)
        fitted=list(pool.map(t.job,[(stage,scenes[e['id']],e,e['kd']) for e in original]))
        rows=gather(base/'fit',original,scenes,'sr9')+gather(stage,fitted,scenes,'fit1')
        scores=stats(rows)
        selected=pick(scores)
        frozen=root/'frozen.json'
        write(frozen,dict(plan=sha(root/'plan.json'),original=original,fit1=fitted,stats=scores,selected=selected))
        digest=sha(frozen)
        print('FROZEN',selected,digest,scores,flush=True)
        check=read(base/'check.json')['trials'][:16]
        jobs=[]
        for model in ('sr9','fit1'):
            out=root/(model+'_check')
            for item in check:
                e=dict(item,case=f'k{selected:02d}_v200_'+item['terrain'],kd=selected)
                (out/e['case']).mkdir(exist_ok=True,parents=True)
                a=(out,scenes[e['id']],e,selected)
                jobs.append(pool.submit(sr9_job,(*a,src)) if model=='sr9' else pool.submit(t.job,a))
        entries=[x.result() for x in jobs]
        require(sha(frozen)==digest,'selection modified')
        write(root/'check.json',dict(frozen=digest,sr9=entries[:16],fit1=entries[16:]))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
