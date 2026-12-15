"""Causal replay audit, on D only. No new commands or operations on hardware."""
from pathlib import Path
import sys,json
from .time_source import read,require,save,digest,PINS
from .time_join import cover,span,basic,maps
from .time_bound import MS

def run(dest):
    dest.mkdir()
    rows,frames,events,streams,paths,files=read()
    out=basic(paths,streams)
    save(dest/'接收.csv',out)
    direct=span(paths,frames)
    save(dest/'分段.csv',direct)
    items=cover(frames,streams)
    save(dest/'重估.csv',items)
    save(dest/'换算.csv',maps(items))
    print("core",len(direct),len(items),flush=True)
    from .time_burst import summary
    summary(paths,items,dest)
    from .time_budget import audit,spans
    audit(dest,rows,frames,events,paths)
    spans(dest,items)
    with (dest/'依据.json').open('x') as f:
        json.dump(dict(raw=files,references={str(p):s for p,s in PINS.items()},offline=True,
            code={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('time_*.py'))}),
            f,ensure_ascii=False,indent=2)

if __name__=='__main__':run(Path(sys.argv[1]))
