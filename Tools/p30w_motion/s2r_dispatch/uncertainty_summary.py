"""Report denominators alongside unsupported samples. Requires all three prior passes."""
import sys,platform
from pathlib import Path
from collections import defaultdict
import numpy as np
from .uncertainty import rows,write,put,sha,LOCKS,inventory,check

def aggregate(data,cols,fields):
    by=defaultdict(list)
    for row in data:
        by[tuple(row[k] for k in cols)].append(row)
    for name,group in by.items():
        check(len(group)==120,'incomplete coverage')
        out=dict(zip(cols,name))
        for f in fields:out[f]=sum(int(r[f]) for r in group)
        if 'valid' in out:check(out['observed_yes']==out['valid']+out['false_yes']-out['false_no'],'totals')
        yield out

def run(dest):
    inventory(dest)
    fields=['n','observed_yes','valid','false_yes','false_no']
    for name in ['判定','停稳']:
        write(dest/(name+'总计.csv'),list(aggregate(rows(dest/(name+'分组.csv')),['variant','group'],fields+['missing'])))
    write(dest/'时标总计.csv',list(aggregate(rows(dest/'新旧时标.csv'),['age','method','level'],fields)))
    write(dest/'暂停总计.csv',list(aggregate(rows(dest/'暂停恢复.csv'),['variant'],['truth_2s','estimated_2s','clear_2s','early_still'])))
    by=defaultdict(list)
    for row in rows(dest/'测距逐项.csv'):by[row['variant']].append(row)
    result=[]
    for variant,g in by.items():
        check(len(g)==2696,'incomplete range series')
        a=np.array([int(r['accept']) for r in g],dtype=bool)
        b=np.array([int(r['truth']) for r in g],dtype=bool)
        out=dict(variant=variant,n=len(g),accept=int(a.sum()),false_yes=int((a&~b).sum()),false_no=int((~a&b).sum()),
            allow=sum(int(r['allow']) for r in g),conflict=sum(int(r['conflict']) for r in g))
        for k in ['location_mm','heading_deg','capture_mm','capture_deg']:
            v=[float(r[k]) for r in g if r[k]]
            out['supported']=len(v)
            out[k+'_p95']=np.percentile(v,95) if v else ''
            out[k+'_max']=max(v) if v else ''
        result.append(out)
    write(dest/'测距总计.csv',result)
    put(dest/'versions.json',dict(python=platform.python_version(),numpy=np.__version__,sources=LOCKS,
        modules={p.name:sha(p) for p in sorted(Path(__file__).parent.glob('uncertainty*.py'))},scope='offline simulation replay only'))
if __name__=='__main__':run(Path(sys.argv[1]))
