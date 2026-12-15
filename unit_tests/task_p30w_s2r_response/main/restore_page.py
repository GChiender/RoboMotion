"""Rebuild mission visualization using only the new materialized evidence and local code."""
import tempfile,sys
from pathlib import Path
from unittest.mock import patch
from hashlib import sha256
from s2r_response import chart
from s2r_response.archive import HERE,store,ROOT,write,sha,require
from s2r_response.context import load

def main(o):
    anchor=load(HERE/'锚点.json')
    with tempfile.TemporaryDirectory() as d,patch.object(store,'ROOT',ROOT):
        note=store.materialize(o/'备份',Path(d),anchor)
        out=chart.render(Path(d)/ROOT/"cycle/正式")
        h=sha256(out.encode('utf-8')).hexdigest()
        require(h==sha(HERE.parent/'chart/正式/步频相位.html'),'not reproducible')
    write(HERE/'复盘回读.json',dict(html=h,version=note['version'],files=note['new_paths']))
    print('page rebuilt',h)

if __name__=='__main__':main(Path(sys.argv[1]))
