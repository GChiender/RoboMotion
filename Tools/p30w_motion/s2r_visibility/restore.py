"""Verify three local versions in a blank directory and rebuild the index and four pages."""
from pathlib import Path
import json, tempfile
from . import catalog, view, wheels
from .store import ROOT, safe_copy, require, sha
from s2r_settle.catalog import relative
from s2r_recovery import restore as prior

VERSION = '1e08e73cc1ef6a17d806b4701b2f0ae1ca077b83f448261070001162cad248b1'
INDEX = 'b58c4989fc3afc2912db9301960d1c6faafabdc7738f51d2f019572b2f6ecee7'
RECEIPT = '5465d4c82f0137c95eb4492291eb7a4706c665bcb4834142d020f74538649d78'
SQLITE = 'a6839e4b2b79a232e5eb343dc3f0975905ea407dc0592625a11bafe497a75c7b'
HTML = 'f07de1560e66c9648d7eac553ef895d04a597b28f84e530fdd6335457b8eb597'
BRAKE = '5dd589aaf1752e2439fc8426d9d6c6a7dc92c8624cc57d172803d00b15ab0da1'
HERE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_visibility/main'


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
    require(len(items)==1446 and result['state']=='offline_rehearsal_verified'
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
    require(len(seen)==1105 and result['file_count']==len(seen)+1, 'objects')
    db = out/'visible.sqlite3'
    counts = catalog.index(out,previous,db)
    require(sha(db)==SQLITE==sha(HERE/'巡检.sqlite3'), 'database')
    viewer = out/'visible.html'
    view.main(out/ROOT,viewer)
    require(sha(viewer)==HTML==sha(HERE/'交付对照.html'), 'viewer')
    brake = out/'wheels.html'
    brake.write_text(wheels.render(out/ROOT/'brake'),encoding='utf-8')
    require(sha(brake)==BRAKE==sha(HERE/'制动对照.html'), 'brakes')
    return dict(version=VERSION, local_receipt=str(receipt), index_sha256=INDEX,
                new_paths=len(items), unique_objects=len(seen), remote_uploaded=False,
                local_bytes_including_index=result['total_bytes'], sqlite_sha256=SQLITE,
                html_sha256=HTML, brake_sha256=BRAKE, **counts)


def recover(backup):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        prior.base.restore(backup,out)
        old = prior.delta(backup,out,out/'full.sqlite3')
        result = delta(backup,out,out/'crossing.sqlite3')
        paths = sum(prior.base.SIZES)+old['new_paths']+result['new_paths']
        require(paths==34336==result['files'], 'missing path')
        result.update(previous_version=prior.VERSION,base=prior.base.VERSION,
                      restored_trees=len(prior.base.SIZES)+2,restored_paths=paths,rebuilt_pages=4)
        return result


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
