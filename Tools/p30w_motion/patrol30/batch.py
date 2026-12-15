"""Run all distinct layouts, with explicit nominal and failure experiments."""
import os
for flag in ['LANGCHAIN_TRACING_V2','LANGSMITH_TRACING']:os.environ[flag]='false'
import sys,json,hashlib,platform
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from .mission import CASES,simulate,BASE,plan
from .dispatch import _AGENT
from .scenes import scenes
from .route import itinerary
def dump(file,data):
    with file.open('x') as f:json.dump(data,f,ensure_ascii=False,indent=2,allow_nan=False)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def worker(arg):
    scene,case,folder=arg
    result=simulate(scene,case,folder)
    dump(folder/(result['job']+'.json'),result)
    print(result['job'],result['status'],result['reason'],result['receipts'],result['count'],'OK' if result['passed'] else 'FAIL',flush=True)
    return result

def run(out,workers=8):
    out.mkdir(parents=True)
    root=Path(__file__).resolve().parent
    frozen=[root/(m+'.py') for m in ['scenes','route','mission','dispatch','batch']]
    frozen.extend(_AGENT/(m+'.py') for m in ['protocol','engine','router','interlocks'])
    frozen.extend([BASE/'转向模型/model_v2.json',BASE/'运动策略/policy.json'])
    sources={str(p):sha(p) for p in frozen}
    dump(out/'inputs.json',dict(sources=sources,python=platform.python_version(),profile='P30W-C0-HW0D3',cases=CASES))
    layouts=scenes()
    assert len(layouts)==30
    for s in layouts:
        d=out/s['id'];d.mkdir()
        counts,tasks=plan(s)
        dump(d/'map.json',dict(**s,legs=itinerary(s),counts=counts,tasks=tasks))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs=[(s,c,out/s['id']) for s in layouts for c in CASES]
        rows=list(pool.map(worker,jobs))
    if sources!={str(p):sha(p) for p in frozen}:raise ValueError('input changed')
    dump(out/'results.json',rows)
    for c in CASES:
        batch=[r for r in rows if r['case']==c]
        print(c,sum(r['passed'] for r in batch),len(batch),Counter(r['reason'] for r in batch))
if __name__=='__main__':run(Path(sys.argv[1]))
