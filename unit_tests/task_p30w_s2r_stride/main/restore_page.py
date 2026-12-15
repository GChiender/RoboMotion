"""Regenerate the offline restart map from the verified checkpoint and transition records."""
import tempfile,sys
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
from s2r_stride import view
from s2r_stride.archive import HERE,store,ROOT,write,sha,require
from s2r_stride.context import load

def main(o):
    anchor=load(HERE/'锚点.json')
    rec=load(HERE/'回读.json')
    with tempfile.TemporaryDirectory() as d,patch.object(store,'ROOT',ROOT):
        note=store.materialize(o/'备份',Path(d),anchor)
        db=HERE/'巡检.sqlite3'
        require(note['version']==rec['version'] and rec['sqlite_sha256']==sha(db),'restored database mismatch')
        out=view.render(Path(d)/ROOT/'resume/正式',db)
        h=sha256(out.encode('utf-8')).hexdigest()
        require(h==sha(HERE.parent/'view/正式/巡检恢复.html'),'not reproducible')
    write(HERE/'复盘回读.json',dict(html=h,version=note['version'],files=note['new_paths']))
    print('page rebuilt',h)
if __name__=='__main__':main(Path(sys.argv[1]))
