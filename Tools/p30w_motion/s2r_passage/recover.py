"""Recover the whole parent chain into an isolated directory, once per verification."""
import json,sys,tempfile,time
from pathlib import Path
from types import SimpleNamespace
from contextlib import nullcontext
from unittest.mock import patch
from s2r_refuge import archive as parent
from s2r_impact import archive_local as store
from s2r_frontier.bundle import require,sha
from .study import HERE,OLD,load,write

def restore(o,wait_seconds=0):
    require(o.resolve()==o and (o/'视觉/通道避让01')==OLD,'source')
    with tempfile.TemporaryDirectory(prefix='offline-passage-') as folder:
        out=Path(folder)
        deadline=time.monotonic()+wait_seconds
        while not (HERE/'已封存.json').is_file():
            require(time.monotonic()<deadline,'no final seal before deadline')
            time.sleep(3)
        from .archive import page
        from .catalog import ROOT,build
        anchor=load(HERE/'锚点.json')
        final=load(HERE/'已封存.json')
        for f,h in final.items():require(sha(HERE/f)==h,'publication key '+f)
        with patch.object(store,'ROOT',ROOT):
            inputs=store._open(o/'备份',out,anchor)
        holder=SimpleNamespace(TemporaryDirectory=lambda:nullcontext(folder))
        with patch.object(parent,'tempfile',holder):
            prev=parent.rebuild(o)
        require(prev==load(parent.HERE/'回读.json') and prev['files']==66413 and
            sha(out/'refuge/巡检.sqlite3')==prev['sqlite_sha256'] and
            sha(out/'refuge/人行通道复盘.html')==prev['html_sha256'],'parent mismatch')
        print('Rebuilt parent',prev['version'],flush=True)
        with patch.object(store,'ROOT',ROOT):
            note=store._copy(*inputs)
        result=out/'passage'
        result.mkdir()
        current=build(out,out/'refuge/巡检.sqlite3',result,note['manifest_sha256'])
        require(current['files']==prev['files']+note['new_paths'] and current['sqlite_sha256']==sha(HERE/'巡检.sqlite3'),'index')
        h=page(out,result)
        require(h==sha(HERE/'全长通道复盘.html'),'HTML')
        note.update(current,restored_paths=current['files'],restored_trees=prev['restored_trees']+1,
            rebuilt_pages=prev['rebuilt_pages']+1,html_sha256=h,
            previous_versions=[*prev['previous_versions'],prev['version']],previous_sqlite_sha256=prev['sqlite_sha256'])
        return note


if __name__=='__main__':
    v=restore(Path(sys.argv[1]),int(sys.argv[2]) if len(sys.argv)>2 else 0)
    if len(sys.argv)>3:write(Path(sys.argv[3]),v)
    print(json.dumps(v,ensure_ascii=False))
