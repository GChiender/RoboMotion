"""If interrupted after recovery, check both original results and rebuild the increment in a new scratch directory."""
import sys,tempfile
from pathlib import Path
from s2r_pivot.recover import finish,load,write,require,sha,parent,HERE
from s2r_pivot.catalog import ROOT,check
out,o=map(Path,sys.argv[1:])
ctrl=load(parent.HERE/'回读.json')
sealed=load(HERE/'已封存.json')
key=load(HERE/'锚点.json')
evidence=out/'delta'/ROOT
assert (HERE/'recovery.log').read_text().splitlines()[-1]=='Rebuilt parent '+ctrl['version']
assert sha(evidence/'SHA256SUMS')==key['manifest_sha256'] and len(check(evidence))+1==key['new_paths']
assert sha(out/'pivot/巡检.sqlite3')==sealed['巡检.sqlite3']
with tempfile.TemporaryDirectory() as d:
    receipt=finish(o,Path(d),out/'legacy',ctrl)
    assert receipt['sqlite_sha256']==sealed['巡检.sqlite3']
    write(HERE/'回读.json',receipt)
    print('Restored both copies',receipt['restored_paths'],receipt['sqlite_sha256'])
