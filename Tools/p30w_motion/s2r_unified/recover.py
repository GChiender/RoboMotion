"""Restore the previous local index before adding station checks."""
from pathlib import Path
import tempfile,sys,json
from unittest.mock import patch
from s2r_frameguard import recover as parent
from s2r_frontier.bundle import sha,require,safe_copy
from s2r_impact import archive_local as store
from s2r_station.rooms import write,load
from .run import HOME as HERE
DATABASE="3e639f80a455a61a5ba6b8e339d83a62086bab68d1fdc32916fdc175c5d71263"

def before(o,dest):
    from s2r_frameguard import catalog
    dest.mkdir(exist_ok=True)
    require(not any(dest.iterdir()) and dest.resolve()==dest,'empty scratch')
    build=catalog.build
    f=dest/'巡检.sqlite3'
    def collect(scratch,old,result,digest):
        proof=build(scratch,old,result,digest)
        safe_copy(result/f.name,f)
        return proof
    from s2r_pairpath import recover as checkpoint
    def prior52(o,root):
        source=checkpoint.HERE/'上版回读'
        root.mkdir(exist_ok=True)
        require(not any(root.iterdir()) and sha(source/f.name)==checkpoint.DATABASE and
                load(source/'上版.json')==load(checkpoint.parent.HERE/'回读.json'),'invalid checkpoint 52')
        safe_copy(source/f.name,root/f.name)
        safe_copy(source/'上版.json',root/'上版.json')
        print('Checkpoint 52',sha(root/f.name),flush=True)
    with patch.object(checkpoint,'before',prior52),patch.object(catalog,'build',collect):
        restored=parent.restore(o)
    require(sha(f)==restored['sqlite_sha256']==DATABASE and restored==load(parent.HERE/'回读.json'),'parent mismatch')
    write(dest/'上版.json',restored)
    print('Verified parent',restored['files'],sha(f),flush=True)

def after(o,dest):
    from .catalog import ROOT,build
    from .atlas import render
    prev=load(dest/'上版.json')
    old=dest/'巡检.sqlite3'
    require(prev==load(parent.HERE/'回读.json') and sha(old)==DATABASE,'unexpected database')
    with tempfile.TemporaryDirectory(prefix='unified-delta-') as folder:
        scratch=Path(folder)
        with patch.object(store,'ROOT',ROOT):
            note=store.materialize(o/'备份',scratch,load(HERE/'锚点.json'))
        result=scratch/'output'
        result.mkdir()
        now=build(scratch,old,result,note['manifest_sha256'])
        require(now['files']==prev['files']+note['new_paths'] and now['sqlite_sha256']==sha(HERE/old.name),'index')
        page=scratch/'巡检地图.html'
        page.write_text(render(scratch/ROOT))
        require(sha(page)==sha(HERE/page.name),'rebuilt viewer')
        return dict(note,**now,restored_paths=now['files'],restored_trees=prev['restored_trees']+1,
            rebuilt_pages=prev['rebuilt_pages']+1,previous_versions=[*prev['previous_versions'],prev['version']],
            previous_sqlite_sha256=prev['sqlite_sha256'],unified_page=sha(page))
def restore(o):
    with tempfile.TemporaryDirectory(prefix='unified-index-') as folder:
        dest=Path(folder)/'base'
        before(o,dest)
        return after(o,dest)
if __name__=='__main__':
    mode=sys.argv[1];o=Path(sys.argv[2])
    if mode=='before':before(o,Path(sys.argv[3]))
    elif mode=='after':write(HERE/'回读.json',after(o,Path(sys.argv[3])))
    elif mode=='restore':print(json.dumps(restore(o),ensure_ascii=False))
    else:raise ValueError('invalid action')
