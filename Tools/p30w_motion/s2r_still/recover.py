"""Materialize historical layers into scratch and preserve only the verified index between phases."""
from pathlib import Path
import tempfile,sys,json
from unittest.mock import patch
from s2r_lighting import recover as parent
from s2r_frontier.bundle import sha,require,safe_copy
from s2r_impact import archive_local as store
from .context import write,load,HERE
DATABASE="9c54772827ac3dbd12ff7d4fec59f7d1020c1131311e5a11540250ba82d7b175"

def before(o,dest):
    from s2r_lighting import catalog
    dest.mkdir(exist_ok=True)
    require(not any(dest.iterdir()) and dest.resolve()==dest,'empty scratch')
    # Each historical layer owns its own workspace. Only export the rebuilt index.
    build=catalog.build
    f=dest/'巡检.sqlite3'
    def collect(scratch,old,result,digest):
        proof=build(scratch,old,result,digest)
        safe_copy(result/f.name,f)
        return proof
    with patch.object(catalog,'build',collect):
        restored=parent.restore(o)
    require(sha(f)==restored['sqlite_sha256']==DATABASE and restored==load(parent.HERE/'回读.json'),'parent mismatch')
    write(dest/'上版.json',restored)
    print('Verified parent',restored['files'],sha(f),flush=True)

def after(o,dest):
    from .catalog import ROOT,build
    prev=load(dest/'上版.json')
    old=dest/'巡检.sqlite3'
    require(prev==load(parent.HERE/'回读.json') and sha(old)==DATABASE,'unexpected database')
    with tempfile.TemporaryDirectory(prefix='still-delta-') as folder:
        scratch=Path(folder)
        with patch.object(store,'ROOT',ROOT):
            note=store.materialize(o/'备份',scratch,load(HERE/'锚点.json'))
        result=scratch/'still'
        result.mkdir()
        now=build(scratch,old,result,note['manifest_sha256'])
        require(now['files']==prev['files']+note['new_paths'] and now['sqlite_sha256']==sha(HERE/old.name),'index')
        note.update(now,restored_paths=now['files'],restored_trees=prev['restored_trees']+1,
            rebuilt_pages=prev['rebuilt_pages'],previous_versions=[*prev['previous_versions'],prev['version']],
            previous_sqlite_sha256=prev['sqlite_sha256'])
        from .compare import render
        report=scratch/'驻停对照.html'
        report.write_text(render(load(scratch/ROOT/'姿态/核验/复盘.json')))
        require(sha(report)==sha(HERE/report.name),'inconsistent interactive report')
        note.update(rebuilt_pages=prev['rebuilt_pages']+1,still_page=sha(report))
        return note
def restore(o):
    with tempfile.TemporaryDirectory(prefix='still-index-') as folder:
        dest=Path(folder)/'base'
        before(o,dest)
        return after(o,dest)

if __name__=='__main__':
    mode=sys.argv[1];o=Path(sys.argv[2])
    if mode=='before':before(o,Path(sys.argv[3]))
    elif mode=='after':write(HERE/'回读.json',after(o,Path(sys.argv[3])))
    elif mode=='restore':print(json.dumps(restore(o),ensure_ascii=False))
    else:raise ValueError(mode)
