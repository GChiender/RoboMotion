"""Manual offline continuation after the previous process has exited."""
from concurrent.futures import ProcessPoolExecutor,as_completed
from pathlib import Path
import sys, tempfile
from s2r_sweep.study import design,job,HERE,require,load,write

def main(n):
    cfg,model=design(True)
    dest=HERE/'宽带'
    require(load(dest/'设计.json')==cfg and not (dest/'回执.json').exists(),'source')
    todo=[]
    park=Path(tempfile.mkdtemp(prefix='中断保留-',dir=HERE))
    for s,k,a in cfg['jobs']:
        d=dest/k/a
        if (d/(s+'-run.json')).is_file() and (d/(s+'-gate.json')).is_file():continue
        todo.append((s,k,a))
        for f in sorted(d.rglob(s+'[-_]*'),key=lambda x:len(x.parts)):
            if not f.exists():continue
            moved=park/f.relative_to(dest)
            moved.parent.mkdir(parents=True,exist_ok=True)
            f.rename(moved)
    print(len(todo),park,flush=True)
    with ProcessPoolExecutor(n) as pool:
        futures={pool.submit(job,(dest,model,cfg,*r)):r for r in todo}
        for f in as_completed(futures):
            f.result()
            print('DONE',*futures[f],flush=True)
    write(dest/'回执.json',[load(dest/k/a/(s+'-run.json')) for s,k,a in cfg['jobs']])

if __name__=='__main__':main(int(sys.argv[1]))
