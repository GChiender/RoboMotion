"""Run the original inventory checks with concurrent content reads for large payloads."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch
import json,sys
from s2r_impact import objects as original

def audit(target):
    check=original.require
    check(not target.exists() and not target.is_symlink(),'new database required')
    check(not target.with_suffix('.json').exists(),'new report required')
    ar=original.b.ar
    version=original.b.delivery._version
    checksum=ar.checksum
    plans=original.plans
    seen=set()
    pending={}
    def lookup(p):
        if p not in pending:return checksum(p)
        before,future=pending.pop(p)
        digest=future.result()
        check(before==version(p),'input changed while reading')
        return digest
    def read(base,folder):
        for batch,files,receipt in plans(base,folder):
            for p,_,_,size in files:
                if p in seen:continue
                seen.add(p)
                if size>=262144:pending[p]=(version(p),pool.submit(checksum,p))
            yield batch,files,receipt
            check(not pending,'unread source')
    with ThreadPoolExecutor(max_workers=8) as pool,patch.object(ar,'checksum',lookup),patch.object(original,'plans',read):
        data=original.inventory(original.b.ROOT,target)
    check(data['distinct_local_sources']==len(seen),'file count')
    with target.with_suffix('.json').open('x') as f:print(json.dumps(data,indent=2),file=f)
    print(data)
if __name__=='__main__':audit(Path(sys.argv[1]))
