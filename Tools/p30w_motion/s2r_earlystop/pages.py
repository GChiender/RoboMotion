"""Rebuild both new HTML views from a fresh materialization of only this backup version."""
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import sys,json
from . import routes_page,view
from .catalog import ROOT
from .recover import store,HERE,load,sha,require,write

def rebuild(o):
    rec=load(HERE/'回读.json')
    with TemporaryDirectory(prefix='p30w-review-') as directory:
        dest=Path(directory)
        with patch.object(store,'ROOT',ROOT):
            info=store.materialize(o/'备份',dest,load(HERE/'锚点.json'))
        require(rec['version']==info['version'] and not rec['remote_uploaded'],'version')
        pages={}
        for name,module in [('面板复核',view),('新图巡检',routes_page)]:
            page=dest/(name+'.html')
            page.write_text(module.render(dest/ROOT),encoding='utf8')
            known=HERE.parent/'view/正式'/page.name
            require(sha(page)==sha(known),'page provenance')
            pages[name]=dict(path=str(known),sha256=sha(page))
        require(rec['earlystop_page']==pages['面板复核']['sha256'],'panel replay')
        return dict(version=rec['version'],html=rec['earlystop_page'],path=pages['面板复核']['path'],
            pages=pages,method='local_materialization',remote_uploaded=False)
if __name__=='__main__':
    note=rebuild(Path(sys.argv[1]))
    if len(sys.argv)==3:write(Path(sys.argv[2]),note)
    else:print(json.dumps(note,ensure_ascii=False))
