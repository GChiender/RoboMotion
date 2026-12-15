"""Reconstruct the preceding batch from a previously verified layer 55 checkpoint."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys,json
from s2r_gapstudy import recover as previous
from s2r_gapstudy import catalog as prev
from s2r_impact import archive_local as store
from s2r_frontier.bundle import require,sha,safe_copy
from s2r_station.rooms import load,write
DB="92bd04e96daf4131b899d67e927760b41319ab2710f662a2dc0e65af438b8a7a"
from .plant import HERE,PARENT,PIN

def before(o,dest):
    root=(PARENT/"main")
    require(sha(root.parent/'SHA256SUMS')==PIN,'unexpected parent')
    dest.mkdir()
    build=prev.build
    def collect(scratch,old,result,digest):
        checks=build(scratch,old,result,digest)
        safe_copy(result/'巡检.sqlite3',dest/'巡检.sqlite3')
        return checks
    with patch.object(prev,'build',collect):
        note=previous.after(o,root/'恢复基线')
    require(note==load(root/'回读.json') and sha(dest/'巡检.sqlite3')==DB,'parent restore')
    write(dest/'上版.json',note)
    print('layer 56',note['files'],DB,flush=True)

def after(o,dest):
    from .catalog import ROOT,build
    from .view import render
    parent=load(dest/'上版.json')
    require(parent==load((PARENT/"main")/'回读.json') and sha(dest/'巡检.sqlite3')==DB,'parent checkpoint')
    with TemporaryDirectory() as d:
        tmp=Path(d)
        with patch.object(store,'ROOT',ROOT):
            note=store.materialize(o/'备份',tmp,load(HERE/'锚点.json'))
        out=tmp/'out'
        out.mkdir()
        checks=build(tmp,dest/'巡检.sqlite3',out,note['manifest_sha256'])
        page=out/'信号对照.html'
        page.write_text(render(tmp/ROOT))
        require(sha(page)==sha(HERE/page.name) and checks['sqlite_sha256']==sha(HERE/'巡检.sqlite3')
            and checks['files']==parent['files']+note['new_paths'],'reproduction')
        return dict(note,**checks,previous_sqlite_sha256=DB,restored_paths=checks['files'],
             previous_versions=[*parent['previous_versions'],parent['version']],rebuilt_pages=parent['rebuilt_pages']+1,
             restored_trees=parent['restored_trees']+1,view_sha256=sha(page))

if __name__=='__main__':
    mode=sys.argv[1];o=Path(sys.argv[2])
    if mode=='before':before(o,HERE/'恢复基线')
    elif mode=='after':write(HERE/'回读.json',after(o,HERE/'恢复基线'))
    elif mode=='restore':
        with TemporaryDirectory() as d:
            x=Path(d)/'prior';before(o,x)
            proof=after(o,x)
            require(proof==load(HERE/'回读.json'),'restoration')
            print(json.dumps(proof,ensure_ascii=False))
    else:raise ValueError(mode)
