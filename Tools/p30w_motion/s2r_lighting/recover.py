"""Materialize historical layers into scratch and preserve only the verified index between phases."""
from pathlib import Path
import tempfile,sys,json
from unittest.mock import patch
from s2r_scenecam import recover as parent
from s2r_frontier.bundle import sha,require,safe_copy
from s2r_impact import archive_local as store
from .context import write,load,HERE
DATABASE="dca55e068f283b1a3727880efcd09c57297f2b2027cc8dceadc08bb1cb27c1f3"

def before(o,dest):
    from s2r_scenecam import catalog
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
    with tempfile.TemporaryDirectory(prefix='lighting-delta-') as folder:
        scratch=Path(folder)
        with patch.object(store,'ROOT',ROOT):
            note=store.materialize(o/'备份',scratch,load(HERE/'锚点.json'))
        result=scratch/'lighting'
        result.mkdir()
        now=build(scratch,old,result,note['manifest_sha256'])
        require(now['files']==prev['files']+note['new_paths'] and now['sqlite_sha256']==sha(HERE/old.name),'index')
        note.update(now,restored_paths=now['files'],restored_trees=prev['restored_trees']+1,
            rebuilt_pages=prev['rebuilt_pages'],previous_versions=[*prev['previous_versions'],prev['version']],
            previous_sqlite_sha256=prev['sqlite_sha256'])
        from . import view
        page=scratch/'双摄光照.html'
        page.write_text(view.render(scratch/ROOT),encoding='utf8')
        require(sha(page)==sha(HERE.parent/'view/正式'/page.name),'page')
        from . import routes
        atlas=scratch/'返航对照.html'
        atlas.write_text(routes.render(load(scratch/ROOT/'返航轨迹.json')),encoding='utf8')
        require(sha(atlas)==sha(HERE/atlas.name),'route page')
        note.update(rebuilt_pages=prev['rebuilt_pages']+2,lighting_page=sha(page),return_page=sha(atlas))
        return note

def restore(o):
    with tempfile.TemporaryDirectory(prefix='lighting-index-') as folder:
        dest=Path(folder)/'base'
        before(o,dest)
        return after(o,dest)

if __name__=='__main__':
    mode=sys.argv[1];o=Path(sys.argv[2])
    if mode=='before':before(o,Path(sys.argv[3]))
    elif mode=='after':write(HERE/'回读.json',after(o,Path(sys.argv[3])))
    elif mode=='restore':print(json.dumps(restore(o),ensure_ascii=False))
    else:raise ValueError(mode)
