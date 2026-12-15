"""Independent readback of both service and throughput, not importing detector code."""
from pathlib import Path
import csv,json
from statistics import median
from hashlib import sha256
from math import isclose

T=Path(__file__).parent
OUT=T/'正式'
OLD=T.parents[1]/'task_p30w_s2r_rate/gpu/正式'
def readfile(name):
    with name.open() as f:return list(csv.DictReader(f))
def close(a,b):
    assert isclose(a,b,abs_tol=0.000001), (a,b)

def main():
    source=readfile(OLD/'逐对.csv')[:584]
    clocks=json.loads((T/'时钟.json').read_text())
    packed=readfile(OUT/'逐对.csv')
    study=readfile(OUT/'实测.csv')
    assert len(study)==6 and len(packed)==6*584
    assert (OUT/'启动.json').read_bytes()==(T/'run/启动.json').read_bytes()
    for group,stats in enumerate(study):
        arm=stats['arm']
        full=packed[group*584:(group+1)*584]
        assert readfile(T/'run'/(arm+'.csv'))==full
        assert [int(t['due_ns']) for t in full]==clocks[arm.lstrip('abcdefghijklmnopqrstuvwxyz')]
        rows=full[8:]
        overlap=0
        stamps=[]
        for j,(r,old) in enumerate(zip(rows,source[8:],strict=True)):
            assert int(r['order'])==8+j and int(r['seq'])==4473+j and int(r['warm'])==0
            for k in ('terminal0','terminal2','detail0','detail2','crops'):
                assert r[k]==old[k]
            t,u,v,w=[int(r[k+'_ns']) for k in ('due','submit','begin','finish')]
            assert t<=u<=v<w
            assert w-t==int(r['due_latency_ns'])==int(r['service_ns'])+int(r['wait_ns'])+u-t
            stamps.append((v,w))
        # Sum all pairwise intersections rather than using a concurrency sweep.
        for i,(b,e) in enumerate(stamps):
            for a,f in stamps[:i]:
                overlap+=max(0,min(e,f)-max(a,b))
        close(overlap/1e6,float(stats['overlap_ms']))
        close(median(e-b for b,e in stamps)/1e6,float(stats['service50']))
        close(576e9/stamps[-1][1],float(stats['pairs_s']))
        if arm=='overlap0':assert overlap>0
        if arm=='overlap15':assert len({r['slot'] for r in rows})==2 and overlap>0
    print('VERIFIED',len(study),'arms,',len(study)*576,'pairs,',len(study)*1152,'historical views')

if __name__=='__main__':
    if not __debug__:raise ValueError('enable assertions')
    main()
