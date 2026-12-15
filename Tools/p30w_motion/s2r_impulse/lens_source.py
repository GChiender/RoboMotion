"""Create only the local locator rows needed by the six capture windows."""
import csv,hashlib,sys
from pathlib import Path
from .sight import read,MOTION,EVENTS
SOURCE='1f143b0507159d695ba79c92d610614456dc388ecd334578a94ad6d8f7e3575d'

def build(origin,paired,dest):
    if hashlib.sha256(origin.read_bytes()).hexdigest()!=SOURCE:raise ValueError('frozen image list')
    with origin.open() as f:rows=list(csv.DictReader(f))
    index={(r['event'],r['camera'],r['seq']):r for r in rows}
    if len(index)!=len(rows):raise ValueError('duplicate source')
    times={q['clip']:q['on_ns'] for q in read(MOTION) if q['lag']=='0'}
    with paired.open(encoding='utf-8-sig') as f:pairs=list(csv.DictReader(f))
    frames={}
    for r in pairs:
        for field,edge in [('start_seq','begin_ns'),('end_seq','end_ns')]:
            k=(r['event'],r['camera'],r[field])
            q=index[k]
            if q['board_ns']!=r[edge] or k[0]!=EVENTS[r['clip']]:raise ValueError('incompatible capture')
            frames[k]=dict(clip=r['clip'],on_ns=times[r['clip']],**{s:q[s] for s in ('event','camera','seq','segment','idx','board_ns','sha256')})
    with dest.open('x',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(next(iter(frames.values()))))
        out.writeheader()
        out.writerows(frames.values())
    print('frames',len(frames))
if __name__=='__main__':build(*map(Path,sys.argv[1:]))
