"""Local three-route matrix and single-mission dispatcher for the sealed split-stop candidate."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,json
from .agent import stringify
from .split import ROOT,ex,first,require,load,sha
from .split_score import prepare,score,read

def triplet(rows):
    if (len(rows)!=3 or len({r['site'] for r in rows})!=1 or
        {r['kind'] for r in rows}!={'avoid_clear','avoid_left','avoid_right'}):
        raise ValueError('group')
    out=dict(site=rows[0]['site'],deployment='REVIEW',failures={})
    for m in ['base','long','split']:
        votes=[r[m+'_passed'] for r in rows]
        require(set(votes)<={'0','1'},'invalid result')
        out[m]=sum(map(int,votes))
    out['failures']={r['kind']:r['split_reason'] for r in rows if r['split_passed']=='0'}
    return out

def entries():
    root=ROOT/'正式'
    file=root/'逐任务.csv'
    note=load(root/'回执.json')
    require(note['device'] is False and sha(file)==note['tables'][file.name],'scores')
    rows=read(file)
    require(len(rows)==96 and {r['site'] for r in rows}=={'U'+str(i) for i in range(801,833)},'sites')
    return rows

def fleet():
    rows=entries()
    sites=[triplet([r for r in rows if r['site']==s]) for s in sorted({r['site'] for r in rows})]
    return dict(maps=sites,complete_triplets={m:sum(v[m]==3 for v in sites) for m in ('base','long','split')},
        total_steps=sum(int(v['steps']) for v in rows),signed=sum(int(v['split_signed']) for v in rows),
        strategy='split',device=False,authorized=False,simulated=True,deployment='REVIEW')

def standard(site,side):
    if side not in ('clear','left','right'):raise ValueError('task')
    key=['standard','medium',site,'avoid_'+side,'lookout']
    row,=[r for r in entries() if [r['site'],r['kind']]==key[2:4]]
    d,j,phase,_,stored,refs,expected=next(args for args in prepare(ROOT/'三维') if args[1]==key)
    with TemporaryDirectory(prefix='offline-split-') as folder:
        root=Path(folder)/'三维'
        path=ex.old.folder(root,key)/key[3]/key[4]/'mask/alert'
        ex.study.runs.e.previous.sim.tx.prepare(path,d['cfg']['maps'])
        record=first.run((root,ex.study.model(),d,'split',j))
        require(record==stored,'different outcome')
        r,losses=score((d,j,phase,root,record,refs,expected))
        require(stringify(r)==row,'inconsistent replay')
        return dict(site=site,case=side,strategy='split',reason=r['split_reason'],screen=r['split_passed'],
            provider=r['provider'],proposal='scripted',steps=r['steps'],signed=r['split_signed'],
            peak_deg=r['split_peak_deg'],trace=r['split_trace'],reproduced=True,device=False,authorized=False,deployment='REVIEW')

if __name__=='__main__':
    print(json.dumps({'fleet':fleet,'standard':standard}[sys.argv[1]](*sys.argv[2:]),ensure_ascii=False))
