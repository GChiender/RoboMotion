"""Counterfactual interface ablations. These reset the graph, not a time-continuous trial."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from collections import Counter
import sys
from .rgb_drive import csvrows,write,put,probe,signal,Evidence,require

def ablate(pair):
    group,a,b,prior=pair
    out=dict(group=group,seq=prior['seq'])
    x,y=[Evidence(bool(int(v['alarm'])),bool(int(v['near']) or int(v['uncertain']))) for v in (a,b)]
    for k,e in zip(('video0','video2'),(x,y)):
        # Deliberately bad semantics for the offline counterexample: treating a missing side as a clear view.
        raw=probe(signal(e,None,strict=False))
        require(raw['permit']==(not e.alarm and not e.person),'single-view control')
        out[k+'_alone']=raw['status']
        out[k+'_lost_warning']=int(raw['permit'] and prior['v10_only']=='HOLD')
    flag=Evidence(x.alarm or y.alarm,x.person or y.person,False,prior['isolated']!='REVIEW')
    request=probe(signal(flag,None,strict=False),running=True)
    require(request['permit']==(prior['isolated']=='ACCEPTED'),'running mismatch')
    out['running_without_guard']=request['status']
    miss=probe(signal(x._replace(valid=False,unknown=True),True),running=True)
    require(not miss['permit'] and 'STOP' in miss['effects'],'loss must stop')
    out['incomplete']=miss['status']
    return out

def main(dest):
    stats={}
    with ProcessPoolExecutor(max_workers=3) as pool:
        for tag in ('C','D'):
            rows=csvrows(dest/(tag+'.csv'))
            pairs=csvrows(dest/(tag+'_probe.csv'))
            jobs=[(tag,a,b,z) for a,b,z in zip(rows[::2],rows[1::2],pairs,strict=True)]
            result=list(pool.map(ablate,jobs,chunksize=24))
            write(dest/(tag+'_blind.csv'),result)
            stats[tag]={k:Counter(v[k] for v in result) for k in list(result[0])[2:]}
            print(tag,stats[tag],flush=True)
    put(dest/'blind.json',stats)
if __name__=='__main__':main(Path(sys.argv[1]))
