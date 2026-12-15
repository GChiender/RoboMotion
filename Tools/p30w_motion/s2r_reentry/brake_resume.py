"""Resume an interrupted, unsealed batch using exactly the same job definitions."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from . import brake,brake_extra
from .brake import require,load,write,sha,ex


def resume(root,n,tag):
    d,spec=brake_extra.inputs()
    require(1<=n<=10 and root.name=='三维' and not (root/'回执.json').exists()
            and load(root/'设计.json')==spec,'resume conditions')
    archive=root.parent/tag
    archive.mkdir()
    pending=[]
    kept={}
    preserved={}
    for j in spec['jobs']:
        site=j[2]
        folder=ex.old.folder(root,j)/j[3]/j[4]
        raw=folder/(site+'-raw.npz')
        if raw.exists():
            rec=load(folder/(site+'-run.json'))
            trace,=folder.rglob(site+'_sr9_flat_clean/trace.npz')
            require(sha(trace)==rec['record']['trace'],'completed trace')
            kept[tuple(j)]=dict(raw=sha(raw),result=dict(job=j,record=rec,link=sha(folder/(site+'-link.json'))))
            continue
        pending.append(j)
        matches=list(folder.rglob(site+'*'))
        for p in matches:
            if any(x in matches for x in p.parents):continue
            rel=p.relative_to(root)
            q=archive/rel
            q.parent.mkdir(parents=True,exist_ok=True)
            require(not q.exists(),'interrupted target')
            p.rename(q)
            for f in ([q] if q.is_file() else q.rglob('*')):
                if f.is_file():preserved[str(f.relative_to(archive))]=sha(f)
    write(archive/'断点.json',dict(design=sha(root/'设计.json'),completed=list(kept.values()),
                                   pending=pending,partial=preserved))
    print('kept',len(kept),'pending',len(pending),'incomplete files',len(preserved),flush=True)
    model=ex.study.model()
    with ProcessPoolExecutor(n) as pool:
        for rec in pool.map(brake.run,[(root,model,d,j) for j in pending]):
            kept[tuple(rec['result']['job'])]=rec
    require(brake_extra.inputs()==(d,spec) and len(kept)==84,'unchanged')
    write(root/'回执.json',[kept[tuple(j)] for j in spec['jobs']])


if __name__=='__main__':resume(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
