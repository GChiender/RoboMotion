"""Small exact-dynamics replay after freeze. Writes only a fresh directory and its own temporary files."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from tempfile import TemporaryDirectory
from hashlib import sha256
import sys
from measure import ROOT,tl,rows
from review import load_trace,packet,RUNS,FIR,check,BASE,RAW_KEY,SPIN_KEY,key
from evaluate_settled import group,repeat
from pressure_grid import inputs,one

def compare(path,reference):
    d=load_trace(path)
    src=load_trace(reference)
    check(set(d)==set(src),'trace channels')
    h=sha256()
    for k in sorted(d):
        check(d[k].shape==src[k].shape and d[k].dtype==src[k].dtype and d[k].tobytes()==src[k].tobytes(),(path.name,k))
        h.update(k.encode());h.update(d[k].tobytes())
    return dict(name=path.name,channels=len(d),ticks=len(d['request']),physical_steps=len(d['body']),digest=h.hexdigest())

def run(dest,workers):
    dest.mkdir(parents=True,exist_ok=False)
    traces=[]
    angles=group('samples')
    mirror=('angle',.9,-1.3,150,175)
    raw=list(inputs('overview'))
    with TemporaryDirectory() as work,ProcessPoolExecutor(workers) as ex:
        top=Path(work)
        check_angles=list(ex.map(repeat,[(top,k)for k in angles+[mirror]]))
        expected={key(r,SPIN_KEY):r for r in rows(RUNS/'compare.csv')}
        for k,r in zip(angles,check_angles[:-1],strict=True):
            a=expected[tuple(map(str,k))]
            check(r['record']==a['record'],'wrong mirror')
            name=r['record']
            traces.append(compare(top/name,RUNS/name))
            packet(a,load_trace(top/name))
        item=check_angles[-1]
        extra=top/item['record']
        packet(item,load_trace(extra))
        other=dest/item['record']
        other.write_bytes(extra.read_bytes())
        tl.table(dest/'mirror.csv',[item])
        original={key(r,RAW_KEY):r for r in rows(FIR/'overview.csv')}
        for r in ex.map(one,[(top,'overview',k) for k in raw]):
            names=tuple(map(str,key(r,RAW_KEY)))
            name='_'.join(names[:5])+'.npz'
            traces.append(compare(top/name,FIR/name))
            packet(original[names],load_trace(top/name))
    tl.table(dest/'repeat.csv',traces)
    print('replayed',len(traces),'traces',sum(r['physical_steps']for r in traces),'physics steps, plus one opposite-direction trace')
if __name__=='__main__':
    run(ROOT/sys.argv[1],int(sys.argv[2]))
