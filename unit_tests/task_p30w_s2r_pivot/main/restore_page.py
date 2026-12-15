"""Rebuild mission visualization using only the new materialized evidence and local code."""
import tempfile,sys
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
from s2r_pivot import view
from s2r_pivot.archive import HERE,store,ROOT,write,sha,require
from s2r_pivot.context import load

def main(o):
    anchor=load(HERE/'锚点.json')
    with tempfile.TemporaryDirectory() as d,patch.object(store,'ROOT',ROOT):
        note=store.materialize(o/'备份',Path(d),anchor)
        out=view.render(Path(d)/ROOT/"分轴")
        h=sha256(out.encode('utf-8')).hexdigest()
        require(h==sha(HERE.parent/'view/正式/余转对照.html'),'not reproducible')
    write(HERE/'复盘回读.json',dict(html=h,version=note['version'],files=note['new_paths']))
    print('page rebuilt',h)

if __name__=='__main__':main(Path(sys.argv[1]))
