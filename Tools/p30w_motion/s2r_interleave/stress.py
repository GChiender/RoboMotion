"""Separate sustained run with real inference times for the full candidate horizon."""
from pathlib import Path
import sys,csv,json
from concurrent.futures import ThreadPoolExecutor

def sequence(size,count):
    if size!=5301 or count!=8074:raise ValueError('expected full D stream and reference horizon')
    return [(4465+i)%size for i in range(count+8)]

def main(dest):
    from .stress_run import ref,build,trial
    ref.camera.offline()
    pairs,hashes=ref.camera.batches()
    targets=json.loads((dest/'arrival.json').read_text())
    indices=sequence(len(pairs),len(targets)-8)
    data=[ref.packed(p) for p in pairs]
    ref.require(all(all(m['sequence']==i for _,m in pair) for i,pair in enumerate(data)),'source sequence')
    print('source',len(hashes),len(data),flush=True)
    nets=[build()[0] for _ in range(2)]
    with ThreadPoolExecutor(max_workers=4) as pool,ThreadPoolExecutor(max_workers=2) as units:
        rows=trial('stress15',targets,[data[i] for i in indices],nets,pool,units)
    for i,(r,idx) in enumerate(zip(rows,indices,strict=True)):
        ref.require(r["seq"]==idx,"identity")
        r.update(index=i-8)
    with (dest/'长测.csv').open('x') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    path=Path(sys.argv[2])
    if sys.argv[1]=='prepare':
        from s2r_rate.clock import observations
        from .overlap import clock
        path.mkdir()
        with (path/'arrival.json').open('x') as f:
            json.dump(clock([int(v[5]) for v in observations(2,None)],15),f)
    elif sys.argv[1]=='run':main(path)
    else:raise ValueError('mode')
