"""Rebuild mission visualization using only the new materialized evidence and local code."""
import tempfile,sys
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
from s2r_lookahead import window
from s2r_lookahead.archive import HERE,store,ROOT,write,sha,require
from s2r_lookahead.study import load

def main(o):
    anchor=load(HERE/'锚点.json')
    with tempfile.TemporaryDirectory() as d,patch.object(store,'ROOT',ROOT):
        note=store.materialize(o/'备份',Path(d),anchor)
        out=window.render(Path(d)/ROOT)
        from s2r_lookahead.link_reconcile import verify
        verify(Path(d)/ROOT/"reconcile/正式",Path(d)/ROOT/"link/正式")
        h=sha256(out.encode('utf-8')).hexdigest()
        require(h==sha(HERE.parent/'window/窗口复盘.html'),'not reproducible')
    write(HERE/'复盘回读.json',dict(html=h,version=note['version'],files=note['new_paths']))
    print('page rebuilt',h)

if __name__=='__main__':main(Path(sys.argv[1]))
