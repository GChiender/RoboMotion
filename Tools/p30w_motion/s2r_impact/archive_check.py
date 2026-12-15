"""Full cold reconstruction from the five specified local inventories."""
from pathlib import Path
import json,tempfile,sys
from s2r_frontier.bundle import require,sha
from . import archive_local,catalog,clearance

SQLITE='4ca7fb7431ad601e8eb57bfad46b6fa9c0c90d58001d8dc93f2aebee8e9df0a3'
def rebuild(backup,here):
    anchor=json.loads((here/'锚点.json').read_text())
    require(anchor['manifest_sha256']==catalog.MANIFEST,'experiment')
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        receipt=archive_local.recover(backup,out,anchor)
        data=catalog.build(out,out/'reserve.sqlite3',out)
        require(data['files']==receipt['restored_paths']==42553 and receipt['restored_trees']==19 and
             data['sqlite_sha256']==SQLITE==sha(here/'巡检.sqlite3') and
             data['html_sha256']==catalog.PAGE==sha(here/'横穿与制动.html'),'reconstruction')
        receipt.update(data)
        page=out/'预警提前量.html'
        with page.open('x',encoding='utf-8') as f:f.write(clearance.render(out/archive_local.ROOT))
        receipt['grid_sha256']=sha(page)
        require(sha(page)==sha(here/page.name)=='b9e6938aa61ae468c3046353b845b196273c1228a17d60a08b7710b272a312aa',
            'counterfactual reconstruction')
        receipt['rebuilt_pages']+=2
        return receipt

if __name__=='__main__':
    backup,here=map(Path,sys.argv[1:3])
    report=json.dumps(rebuild(backup,here),ensure_ascii=False,indent=2)
    if len(sys.argv)>3:
        with Path(sys.argv[3]).open('x') as f:print(report,file=f)
    print(report)
