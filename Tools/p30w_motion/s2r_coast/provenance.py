"""Full source names for the frozen historical design. The original basename map is lossy."""
from pathlib import Path
from . import study
from .study import HERE,sha,load,write,require
import sys

def sources():
    root=Path(__file__).resolve().parents[3]
    paths=[HERE/'plan.md',HERE/'排程.md',HERE/'筛查/筛查.csv',
       *(Path(m.__file__) for m in (study,study.hold,study.age,study.pulse,study.prior))]
    items={p.relative_to(root).as_posix():sha(p) for p in paths}
    require(len(items)==len(paths),'duplicate source')
    return items

def snapshot(base):
    items=sources()
    drafts=sorted(p for g in ('回放','提前','新图') for p in (base/g).glob('*/设计.json'))
    require(len(drafts)==7 and all(load(p)['coast']==study.frozen() for p in drafts),'design')
    return dict(stage='postrun',files=items,designs={p.relative_to(base).as_posix():sha(p) for p in drafts})

if __name__=='__main__':
    state=snapshot(HERE)
    dest=HERE/'来源.json'
    if sys.argv[1:] == ['seal']:write(dest,state)
    else:require(load(dest)==state,'source changed')
