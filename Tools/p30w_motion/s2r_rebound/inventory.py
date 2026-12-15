"""Hash older local payloads during the long stress run and append one verified layer."""
from contextlib import contextmanager
from tempfile import TemporaryDirectory
from pathlib import Path
import json,time
from unittest.mock import patch
from s2r_impact import objects as inv
from .checkpoint import HERE,OLD as PREVIOUS,require

def joined(base,temp):
    receipts={}
    for label,files,receipt in prior(base,temp):
        receipts[label]=receipt
        yield label,files,receipt
    require(len(receipts)==json.loads((PREVIOUS/'备份目录.json').read_text())['batches'],'old inventory')
    index=HERE/'锚点.json'
    for _ in range(2500):
        if index.is_file():break
        time.sleep(2)
    version=json.loads(index.read_text())['version']
    observed=set()
    with TemporaryDirectory() as d:
        for label,files,receipt in prior(base,Path(d)):
            if label==version:yield label,files,receipt
            else:require(label in receipts and receipt==receipts[label],'concurrent change')
            observed.add(label)
    require(observed==set(receipts)|{version} and version not in receipts,'layer missing')

prior=inv.plans
if __name__=='__main__':
    out=HERE/'备份目录.sqlite3'
    require(not out.exists() and not out.is_symlink() and not (HERE/'锚点.json').exists(),'initial pass only')
    with patch.object(inv,'plans',joined):
        result=inv.inventory(inv.b.ROOT,out)
    with out.with_suffix('.json').open('x') as fh: print(json.dumps(result,indent=2),file=fh)
    print(result)
