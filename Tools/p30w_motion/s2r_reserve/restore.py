"""Cold recovery of four local versions with SQL and seven offline pages."""
from pathlib import Path
import json,tempfile
from . import catalog,view,rr_view,cam_view
from .store import ROOT,safe_copy,require,sha
from s2r_settle.catalog import relative
from s2r_visibility import restore as previous

VERSION = '17ba9bd262d013a19e094f4eb6e1eaf7deb8cc4321f63e51c07707147b2b8102'
INDEX = '6e829b7224ed2d160074008fc4439d3f1171e79c10f1568fda6cce039092b5e4'
RECEIPT = 'c7d62fcaeab4dc20634eb7c10c69a3de886c62fd8fb5eef1ff571fef64a8dc31'
SQLITE = '67777e6acb1673e901bfdb49f5482fc958606dac6dd62da945c372774116d17c'
PAGES = (('main/巡检对照.html','',view,'2518b69fe099e6d1dbf2aee008869371d1238723b5421eb4b1f772b1a2f5d743'),
         ('rr/轮地对照.html','rr',rr_view,'a8d01368ca9ac145d10546deaad9200bf11283a2cb88ccca5ecde51aeef8c575'),
         ('cam/姿态对照.html','cam',cam_view,'5d105f11eb4de424eab0eaf26c9c01e26672fe7e9776a20bd27ab3074b6e27bf'))
HERE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_reserve'

def delta(backup, out, previous):
    folder = backup/'仿真增量'/VERSION
    source = backup/'.仿真对象'
    for d in (backup, folder, source):
        require(d.is_dir() and d.resolve()==d, 'linked directory')
    manifest = folder/'仿真索引.json'
    receipt = folder/'本地只增回读.json'
    require(not manifest.is_symlink() and sha(manifest)==INDEX, 'index')
    require(not receipt.is_symlink() and sha(receipt)==RECEIPT, 'receipt')
    items = json.loads(manifest.read_text())['files']
    result = json.loads(receipt.read_text())
    require(len(items)==2118 and result['state']=='offline_rehearsal_verified'
            and result['remote_uploaded'] is False, 'coverage')
    seen = set()
    for row in items:
        rel = relative(row['source'])
        name = relative(row['destination']).name
        obj = source/name
        target = out/rel
        require(rel.is_relative_to(ROOT) and obj.stem==row['sha256'] and
                target.resolve().is_relative_to(out.resolve()) and not obj.is_symlink(), 'object')
        require(obj.stat().st_size==row['bytes'] and sha(obj)==row['sha256'], 'damaged')
        safe_copy(obj,target)
        seen.add(name)
    require(len(seen)==1471 and result['file_count']==len(seen)+1, 'objects')
    db=out/'reserve.sqlite3'
    counts=catalog.index(out,previous,db)
    require(sha(db)==SQLITE==sha(HERE/'main/巡检.sqlite3'),'database')
    pages={}
    for name,folder,module,digest in PAGES:
        f=out/Path(name).name
        with f.open('x',encoding='utf-8') as fp:fp.write(module.render(out/ROOT/folder))
        require(sha(f)==digest==sha(HERE/name),name)
        pages[name]=digest
    return dict(version=VERSION,local_receipt=str(receipt),index_sha256=INDEX,
                new_paths=len(items), unique_objects=len(seen),remote_uploaded=False,
                local_bytes_including_index=result['total_bytes'],sqlite_sha256=SQLITE,
                html_sha256=pages,**counts)

def recover(backup):
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        earlier=previous.prior
        earlier.base.restore(backup,out)
        a=earlier.delta(backup,out,out/'full.sqlite3')
        b=previous.delta(backup,out,out/'crossing.sqlite3')
        c=delta(backup,out,out/'visible.sqlite3')
        count=sum(earlier.base.SIZES)+sum(k['new_paths'] for k in (a,b,c))
        require(count==36454==c['files'],'coverage')
        c.update(previous_versions=[earlier.base.VERSION,earlier.VERSION,previous.VERSION],
                 restored_trees=len(earlier.base.SIZES)+3,restored_paths=count,rebuilt_pages=7)
        return c

if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('backup',type=Path)
    parser.add_argument('--report',type=Path)
    args = parser.parse_args()
    report = json.dumps(recover(args.backup),ensure_ascii=False,indent=2)
    if args.report:
        with args.report.open('x') as stream:
            print(report,file=stream)
    print(report)
