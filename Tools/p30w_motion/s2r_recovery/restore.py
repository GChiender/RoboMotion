"""Verify both local archives in a blank directory, including regenerated SQLite and HTML."""
from pathlib import Path
import json, sys, tempfile
from . import catalog, dashboard
from .store import ROOT, safe_copy, require, sha
from s2r_settle.catalog import relative
from s2r_arrival import restore as base

VERSION = '306905773e2aa2fd6d08b5f239fb3325075fc4c1ebc686675072a11368a9e538'
INDEX = '38b158614b7a9df35f93a57b8bc203eee78009979a22e0c051afa0ce57bcb3b0'
RECEIPT = 'e86ee70e841a7aa870778a3262bb3385064703494f3b91c4a3496fb7667ee228'
SQLITE = '87a72b79fb7671bb2f7239285057a031c831e2f5c0b0e857340d8c8694f13a15'
HTML = '9efac1cb5ce1d54f00f6c8587f356948aa3d44c6a2e72c8cca49f48d1c7c8855'
HERE = Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_recovery/main'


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
    require(len(items)==2639 and result['state']=='offline_rehearsal_verified'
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
    require(len(seen)==2086 and result['file_count']==len(seen)+1, 'objects')
    db = out/'crossing.sqlite3'
    counts = catalog.index(out,previous,db)
    require(sha(db)==SQLITE==sha(HERE/'巡检.sqlite3'), 'database')
    viewer = out/'crossing.html'
    viewer.write_text(dashboard.build(out/ROOT),encoding='utf-8')
    require(sha(viewer)==HTML==sha(HERE/'横穿复核.html'), 'viewer')
    return dict(version=VERSION, local_receipt=str(receipt), index_sha256=INDEX,
                new_paths=len(items), unique_objects=len(seen), remote_uploaded=False,
                local_bytes_including_index=result['total_bytes'], sqlite_sha256=SQLITE,
                html_sha256=HTML, **counts)


def recover(backup, full=True):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        if full:
            base.restore(backup,out)
        info = delta(backup,out,out/'full.sqlite3' if full else base.HERE/'巡检.sqlite3')
        info.update(previous_version=base.VERSION, previous_rebuilt=full,
                    restored_trees=16 if full else 1,
                    restored_paths=info['new_paths']+(sum(base.SIZES) if full else 0))
        return info


if __name__=='__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('backup',type=Path)
    parser.add_argument('--delta-only',action='store_true')
    parser.add_argument('--report',type=Path)
    args = parser.parse_args()
    report = json.dumps(recover(args.backup,not args.delta_only),ensure_ascii=False,indent=2)
    if args.report:
        with args.report.open('x') as stream:
            print(report,file=stream)
    print(report)
