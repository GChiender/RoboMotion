"""Finish any uncommitted jobs in a scratch directory. Never replace prior files."""
import sys,shutil,tempfile
from pathlib import Path
from unittest.mock import patch
from s2r_passage import study,crawl
from s2r_passage.study import load,write,sha,HERE,require,runs

def complete(target,cpus):
    slow=target=='慢行'
    service=crawl if slow else study
    dest=HERE/target
    cfg,model=service.design()
    require(load(dest/'设计.json')==cfg and not (dest/'回执.json').exists(),'source')
    todo=[r for r in cfg['jobs'] if not (dest/r[1]/r[2]/(r[0]+'-run.json')).exists()]
    print(len(todo),flush=True)
    if todo:
        with tempfile.TemporaryDirectory() as d:
            tmp=Path(d)/target
            with patch.object(runs,'design',lambda:(cfg,model)),patch.object(runs,'job',service.job):
                runs.launch(tmp,cpus,todo)
            paths=sorted((f for f in tmp.rglob('*') if f.is_file() and f.parent!=tmp),key=lambda f:f.name.endswith('-gate.json'))
            for f in paths:
                path=dest/f.relative_to(tmp)
                if path.exists():require(sha(f)==sha(path),'changed '+str(path))
            for f in paths:
                path=dest/f.relative_to(tmp)
                if not path.exists():
                    path.parent.mkdir(exist_ok=True,parents=True)
                    with path.open('xb') as out,f.open('rb') as src:shutil.copyfileobj(src,out)
    write(dest/'回执.json',[load(dest/k/a/(s+'-run.json')) for s,k,a in cfg['jobs']])

if __name__=='__main__':complete(sys.argv[1],int(sys.argv[2]))
