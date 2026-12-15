"""Materialize historical layers into scratch and preserve only the verified index between phases."""
from pathlib import Path
import tempfile,sys,json
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import patch
from s2r_pivot import recover as parent
from s2r_frontier.bundle import sha,require,safe_copy
from s2r_impact import archive_local as store
from .context import write,load,HERE
DATABASE='4ee0b0e58e53b7b2cef3f268eb1bc9873e47e42706498a7cd14e44262bb57c05'

def before(o,dest):
    dest.mkdir()
    with tempfile.TemporaryDirectory(prefix='response-parent-') as folder:
        hold=SimpleNamespace(TemporaryDirectory=lambda **kw:nullcontext(folder))
        with patch.object(parent,'tempfile',hold):
            restored=parent.restore(o)
        f=Path(folder)/'pivot/巡检.sqlite3'
        require(sha(f)==restored['sqlite_sha256']==DATABASE and restored==load(parent.HERE/'回读.json'),'parent mismatch')
        safe_copy(f,dest/f.name)
        write(dest/'上版.json',restored)
        print('Verified parent',restored['files'],sha(f),flush=True)

def after(o,dest):
    from .catalog import ROOT,build
    prev=load(dest/'上版.json')
    old=dest/'巡检.sqlite3'
    require(prev==load(parent.HERE/'回读.json') and sha(old)==DATABASE,'unexpected database')
    with tempfile.TemporaryDirectory(prefix='response-delta-') as folder:
        scratch=Path(folder)
        with patch.object(store,'ROOT',ROOT):
            note=store.materialize(o/'备份',scratch,load(HERE/'锚点.json'))
        result=scratch/'response'
        result.mkdir()
        now=build(scratch,old,result,note['manifest_sha256'])
        require(now['files']==prev['files']+note['new_paths'] and now['sqlite_sha256']==sha(HERE/old.name),'index')
        note.update(now,restored_paths=now['files'],restored_trees=prev['restored_trees']+1,
            rebuilt_pages=prev['rebuilt_pages'],previous_versions=[*prev['previous_versions'],prev['version']],
            previous_sqlite_sha256=prev['sqlite_sha256'])
        return note

def restore(o):
    with tempfile.TemporaryDirectory(prefix='response-index-') as folder:
        dest=Path(folder)/'base'
        before(o,dest)
        return after(o,dest)

if __name__=='__main__':
    mode=sys.argv[1];o=Path(sys.argv[2])
    if mode=='before':before(o,Path(sys.argv[3]))
    elif mode=='after':write(HERE/'回读.json',after(o,Path(sys.argv[3])))
    elif mode=='restore':print(json.dumps(restore(o),ensure_ascii=False))
    else:raise ValueError(mode)
