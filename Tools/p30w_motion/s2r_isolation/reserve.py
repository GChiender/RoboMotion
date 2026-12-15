"""Post-hoc diagnostic, outside the fixed F3 timing study."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import monotonic_ns,sleep
import json,sys
from .factor import HERE,PREVIOUS,read,save,require,sha
def wait_for(age,elapsed):
    if not all(type(x)==int and x>=0 for x in [age,elapsed]):raise ValueError('invalid timing')
    return 0 if age<160_000_000 else max(0,min(30_000_000,52_000_000-elapsed))
def windows():return [(2576,0),(2576,1),(7682,1),(7682,0)]

class Reserve:
    def __init__(self,workers,gaps,dues,on):
        self.pool=workers
        self.gaps=gaps
        self.dues=dues
        self.on=on
    def submit(self,fn,i,stamp):
        def work():
            delay=wait_for(self.gaps[i-1],self.dues[i]-self.dues[i-1]) if self.on and i else 0
            due=stamp+delay
            while (left:=due-monotonic_ns())>0:sleep(left/1e9)
            row=fn(i,stamp)
            row['reserve_ns']=delay
            return row
        return self.pool.submit(work)

def run(dest):
    from .engine import build,ref,trial
    from .pins import FRESH
    ref.camera.offline()
    require(sha(HERE/'实测/整场.csv')==FRESH,'source')
    dest.mkdir()
    ticks=read(HERE/'处理/交接.csv')[8074:]
    data=[ref.packed(p) for p in ref.camera.batches()[0]]
    nets,meta=zip(*(build() for _ in range(2)))
    with (dest/'配置.json').open('x') as f:
        json.dump(dict(models=meta,setup=sha(HERE/'reserve.md'),code=sha(Path(__file__)),source=FRESH),f)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for n,(j,on) in enumerate(windows()):
            x=ticks[j:j+392]
            require(len(x)==392,'short window')
            ids=[int(r['measure_seq']) for r in x]
            times=[int(r['rx_ns'])-int(x[8]['rx_ns']) for r in x]
            gaps=[int(r['rx_ns'])-int(r['previous_ns']) for r in x]
            with ThreadPoolExecutor(max_workers=2) as units:
                rows,origin=trial('overlap',times,[data[i] for i in ids],nets,pool,Reserve(units,gaps,times,on),ids)
            for i,r in enumerate(rows):r.update(index=i-8,origin=origin,load=0)
            save(dest/('窗口%d.csv'%n),rows)
if __name__=='__main__':run(Path(sys.argv[1]))
