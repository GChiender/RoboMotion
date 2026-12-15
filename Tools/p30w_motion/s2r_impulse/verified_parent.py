"""Rebuild the immediate parent using its separately restored database checkpoint."""
from pathlib import Path
import sys
from unittest.mock import patch
from .recover import before,parent,load,sha,require
from s2r_waitstation import recover as earlier

def use_checkpoint(o,out):
    saved=parent.HERE/'上版回读'
    check=load(saved/'上版.json')
    require(check==load(earlier.HERE/'回读.json') and not check['remote_uploaded']
        and check['restored_trees']==47 and sha(saved/'巡检.sqlite3')==check['sqlite_sha256']==parent.DATABASE,'unverified anchor')
    with patch.object(parent,'restore',lambda base:parent.after(base,saved)):before(o,out)
    print('Verified from 47-layer checkpoint, no remote reads')
if __name__=='__main__':use_checkpoint(*map(Path,sys.argv[1:]))
