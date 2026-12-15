"""Local-only, immutable archive of the sealed Patrol30 simulation. No DSM calls."""
from contextlib import closing
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import sqlite3
import sys
import tempfile
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backup import BASE, NASROOT, ar, nas, delivery, check, inspect_sim, publish_file, write_json

BATCH = '巡检30_20261212_01'
ROOT = BASE / '实验/P30W_Agent巡检'
SOURCE = ROOT / BATCH
OUT = ROOT / ('归档_' + BATCH)
PIN = '9142cca3d8cbf8049badcf965db6658c98e671250d7873486ade0b9aa7927b1f'
INDEX = '巡检索引.sqlite3'
SKIP = {
    '巡检交互回放.html': '交互脚本',
    '验收证据/本轮程序与测试.tar.gz': '程序与测试',
    '验收证据/源码索引.json': '源码清单',
    '调度验证_v1/inputs.json': '本机路径',
    '巡检验收.md': '本机路径',
    '验收证据/audit-results.json': '本机路径',
    '验收证据/frozen.sha256': '本机路径',
}
SCENE = r'P(?:0[1-9]|[12][0-9]|30)'
NEW = r'P3[1-6]'
EVIDENCE = r'(?:-[123]\.png|\.json(?:\.gz)?|\.npz)'
ALLOW = [
    rf'全身调度_v[2-5]/(?:{SCENE}{EVIDENCE}|(?:controller|results)\.json)',
    rf'全身验证/(?:(?:整圈|整圈复核|横向复核)/)?(?:{SCENE}\.(?:json|xml|npz)|(?:audit|metrics)\.json|stops\.csv)',
    rf'新图复验/(?P<new>{NEW})/(?:(?P=new)\.xml|map\.json)',
    rf'新图复验/v5/(?:{NEW}{EVIDENCE}|(?:controller|results)\.json)',
    rf'调度验证_v1/(?P<map>{SCENE})/(?:map\.json|(?P=map)-(?:nominal\.db|'
    r'(?:camera|blocked|combined|cross|drift|pose|link|nominal)(?:-[123]\.png|\.json(?:\.gz)?)))',
    r'验收证据/(?:(?:v[2-5]|new|复跑结果)\.json|audit-rows\.csv)',
]
NAMES = {INDEX, '项目总目标.md', '项目目标.json', '逐场巡检.csv', '全身验证/全身验证说明.md', '调度验证_v1/results.json'}


def eligible(rel):
    return rel in NAMES or any(re.fullmatch(pattern, rel) for pattern in ALLOW)


def copy_once(src, dst, sha):
    ar.regular(src)
    ar.checked(dst)
    if not dst.exists():
        dst.parent.mkdir(parents=True, exist_ok=True)
        def produce(fp):
            with src.open('rb') as s:
                shutil.copyfileobj(s, fp, 1024 * 1024)
            fp.flush()
            check(ar.checksum(Path(fp.name)) == sha, 'copy digest mismatch ' + src.name)
        publish_file(dst, produce)
    check(ar.checksum(dst) == sha, 'conflicting archive ' + dst.name)


def key(rel):
    check(eligible(rel), 'unexpected asset ' + rel)
    ext = Path(rel).suffix
    suffix = {'.xml': '.txt', '.md': '.txt', '.db': '.json', '.sqlite3': '.json'}.get(ext, '')
    name = rel[:-8] + '.jsonl.gz' if rel.endswith('.json.gz') else rel + suffix
    group = '图像' if ext == '.png' else '运控'
    route = f'2026-12-12/{group}/{BATCH}/仿真/{name}'
    delivery._group(route)
    check(nas.ROOT == NASROOT and nas.path_for(route) == NASROOT + '/' + route, 'wrong DSM root')
    return route


def safe(raw):
    check(not any(k in raw for k in (b'/home/', b'/homes/', b'192.168.', b'://'))
          and not ar.sensitive(raw), 'private data')


def inspect(path):
    ar.regular(path)
    if path.suffix in {'.npz', '.png'}:
        inspect_sim(path)
        return
    if path.suffix == '.gz':
        with gzip.open(path, 'rb') as s:
            raw = s.read()
        check(len(raw.splitlines()) == 1, 'expected one JSON line')
        json.loads(raw)
    else:
        raw = path.read_bytes()
        if path.suffix == '.json':
            json.loads(raw)
        if path.suffix == '.xml':
            check(b'<!' not in raw, 'unexpected XML directive')
            root = ET.fromstring(raw)
            check(root.tag == 'mujoco' and all(n.tag not in ('include', 'plugin', 'extension')
                  and 'file' not in n.attrib for n in root.iter()), 'model has external references')
    safe(raw)


# Only these columns are data. Never execute SQL from an archive or transfer SQLite free pages.
INDEX_TABLES = {
    'environments': 'scene TEXT PRIMARY KEY,name TEXT,family TEXT,geometry TEXT,xml TEXT',
    'runs': ('id TEXT PRIMARY KEY,scene TEXT REFERENCES environments,model TEXT,condition TEXT,'
             'met_expectation INTEGER,returned INTEGER,reason TEXT,seconds REAL,receipts INTEGER,'
             'plan INTEGER,position_m REAL,heading_deg REAL,trace TEXT'),
    'inspections': ('id TEXT REFERENCES runs,station INTEGER,seconds REAL,classification TEXT,path TEXT,'
                    'PRIMARY KEY(id,station)'),
}
EVENT_TABLES = {
    'sessions': 'mission TEXT PRIMARY KEY,digest TEXT,state TEXT,open INTEGER',
    'events': 'mission TEXT,event TEXT,digest TEXT,answer TEXT,PRIMARY KEY(mission,event)',
}


def export_db(db, index):
    check(db.execute('PRAGMA integrity_check').fetchall() == [('ok',)] and
          not db.execute('PRAGMA foreign_key_check').fetchall(), 'corrupt database')
    tables = INDEX_TABLES if index else EVENT_TABLES
    check({x for x, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")} == set(tables),
          'unexpected tables')
    return {t: [list(r) for r in db.execute(f'SELECT * FROM {t} ORDER BY rowid')] for t in tables}


def read_db(path, index):
    uri = ar.regular(path).absolute().as_uri() + '?mode=ro&immutable=1'
    with closing(sqlite3.connect(uri, uri=True)) as db:
        return export_db(db, index)


def roundtrip(data, index, target=":memory:"):
    tables = INDEX_TABLES if index else EVENT_TABLES
    check(set(tables) == set(data), 'unexpected export')
    with closing(sqlite3.connect(target)) as db:
        db.execute('PRAGMA foreign_keys=ON')
        for t, cols in tables.items():
            db.execute(f'CREATE TABLE {t} ({cols})')
            n = len(db.execute(f'PRAGMA table_info({t})').fetchall())
            db.executemany(f'INSERT INTO {t} VALUES ({",".join(["?"] * n)})', data[t])
        if index:
            db.execute("CREATE VIEW review AS SELECT id,station,seconds,classification,path "
                       "FROM inspections WHERE classification != 'normal'")
        db.commit()
        check(export_db(db, index) == data, 'restore data mismatch')
    return {t: len(rows) for t, rows in data.items()}


def inventory(path):
    check(ar.checksum(path) == PIN, 'untrusted source manifest')
    files = {}
    for line in path.read_text().splitlines():
        sha, rel = line.split('  ', 1)
        check(rel not in files and (eligible(rel) or rel in SKIP), 'unapproved ' + rel)
        files[rel] = sha
    check(len(files) == 2090 and set(SKIP) <= files.keys(), 'missing evidence')
    return files


def coverage(root, expected):
    found = set()
    for path in ar.checked(root).rglob('*'):
        if not ar.checked(path).is_dir():
            found.add(str(ar.regular(path).relative_to(root)))
    check(found == expected, f'inventory mismatch {len(found ^ expected)}')


OBJECTS = OUT / '候选数据'
DB = OUT / '仅本机原库'
RESTORED = OUT / '独立回读'
MANIFEST = OUT / '本机清单.json'


def is_db(rel):
    return rel == INDEX or rel.endswith('.db')


def prepare():
    records = inventory(SOURCE / 'SHA256SUMS')
    ar.guard(ar.checked(SOURCE), ar.checked(OUT))
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    copy_once(SOURCE / 'SHA256SUMS', OUT / 'SHA256SUMS', PIN)
    entries = []
    total = 0
    for rel, digest in records.items():
        src = SOURCE / rel
        check(ar.checksum(src) == digest, 'source changed ' + rel)
        total += src.stat().st_size
        if rel in SKIP:
            continue
        route = key(rel)
        target = ar.checked(OBJECTS / route)
        if is_db(rel):
            copy_once(src, DB / rel, digest)
            data = read_db(DB / rel, rel == INDEX)
            safe(json.dumps(data, ensure_ascii=False).encode())
            target.parent.mkdir(parents=True, exist_ok=True)
            write_json(target, data)
        else:
            inspect(src)
            copy_once(src, target, digest)
        entries.append({'source': rel, 'sha256': digest, 'bytes': src.stat().st_size,
                        'object': route, 'object_sha256': ar.checksum(target), 'object_bytes': target.stat().st_size})
        if len(entries) % 300 == 0:
            print('已归档', len(entries), flush=True)
    coverage(OBJECTS, {row['object'] for row in entries})
    coverage(DB, {r for r in records if is_db(r)})
    write_json(MANIFEST, {'batch': BATCH, 'source_pin': PIN, 'source_bytes': total, 'exclusions': SKIP,
                          'objects': entries, 'remote_uploaded': False})
    print('本地归档', len(entries), ar.checksum(MANIFEST))


def verified_rows():
    records = inventory(OUT / 'SHA256SUMS')
    meta = json.loads(ar.regular(MANIFEST).read_text())
    rows = meta['objects']
    check(meta['batch'] == BATCH and meta['source_pin'] == PIN and meta['exclusions'] == SKIP and
          [row['source'] for row in rows] == [r for r in records if r not in SKIP], 'wrong manifest')
    coverage(OBJECTS, {key(r) for r in records if r not in SKIP})
    coverage(DB, {r for r in records if is_db(r)})
    for row in rows:
        rel = row['source']
        route = key(rel)
        raw = DB / rel if is_db(rel) else OBJECTS / route
        check(row['object'] == route and row['sha256'] == records[rel] == ar.checksum(raw)
              and row['bytes'] == raw.stat().st_size, 'source mismatch ' + rel)
        file = OBJECTS / route
        check(row['object_sha256'] == ar.checksum(file) and row['object_bytes'] == file.stat().st_size,
              'bad portable object ' + rel)
        if is_db(rel):
            expected = read_db(raw, rel == INDEX)
            canonical = json.dumps(expected, ensure_ascii=False, indent=2, sort_keys=True).encode() + b'\n'
            check(file.read_bytes() == canonical, 'logical database export differs')
    return rows


def rebuild(data, index, file):
    ar.checked(file)
    file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=file.parent) as td:
        temp = Path(td) / 'recovered.db'
        roundtrip(data, index, temp)
        copy_once(temp, file, ar.checksum(temp))
    check(read_db(file, index) == data, 'persisted database differs')


def verify_index(index, expected):
    refs = [p for record in index['environments'] for p in record[-2:]]
    refs.extend(r[-1] for t in ('runs', 'inspections') for r in index[t])
    check(set(refs) <= expected and len(set(refs)) == len(refs) == 1196, 'index references')
    review = sum(r[3] != 'normal' for r in index['inspections'])
    check([len(index[t]) for t in INDEX_TABLES] == [36, 366, 758] and review == 210, 'index counts')
    return review, len(refs)


PORTABLE_PIN = '72699473db47e20e871ca0e8ad5dc3733617b5bf7fede4b3baa8647572a4ed59'


def portable():
    """Restore from transfer candidates and the pinned JSON index alone, no original DB pages."""
    manifest = OUT / '可移植清单.json'
    check(ar.checksum(manifest) == PORTABLE_PIN, 'portable manifest changed')
    rows = json.loads(manifest.read_text())['objects']
    coverage(OBJECTS, {key(row['source']) for row in rows})
    target = OUT / '表级回读'
    exports = {}
    for row in rows:
        rel = row['source']
        obj = OBJECTS / key(rel)
        check(ar.checksum(obj) == row['object_sha256'], 'bad transfer object')
        if is_db(rel):
            rebuild(json.loads(obj.read_text()), rel == INDEX, target / rel)
            exports[rel] = ar.checksum(target / rel)
        else:
            copy_once(obj, target / rel, row['sha256'])
    expected = {r['source'] for r in rows}
    coverage(target, expected)
    index = read_db(target / INDEX, True)
    review, refs = verify_index(index, expected)
    report = dict(batch=BATCH, remote_uploaded=False, local_only=True, portable_sha256=PORTABLE_PIN,
                  references_verified=refs, review=review, sqlite_rebuilt_sha256=exports,
                  files=len(rows), tables={t: len(rows) for t, rows in index.items()})
    write_json(OUT / '表级回读.json', report)
    print('仅由候选数据和可移植清单恢复', len(rows), '重建数据库', len(exports), '引用', refs)


def restore():
    from collections import Counter
    rows = verified_rows()
    tables = Counter()
    for row in rows:
        rel = row['source']
        obj = OBJECTS / row['object']
        if is_db(rel):
            tables.update(roundtrip(json.loads(obj.read_text()), rel == INDEX))
            obj = DB / rel
        copy_once(obj, RESTORED / rel, row['sha256'])
    expected = {r['source'] for r in rows}
    coverage(RESTORED, expected)
    index = read_db(RESTORED / INDEX, True)
    review, references = verify_index(index, expected)
    report = dict(batch=BATCH, local_only=True, remote_uploaded=False, source_pin=PIN,
                  local_manifest_sha256=ar.checksum(MANIFEST), files=len(rows), tables=dict(tables),
                  review=review, references_verified=references, bytes=sum(r['bytes'] for r in rows),
                  portable_bytes=sum(r['object_bytes'] for r in rows), portable_sqlite_exports=31)
    write_json(OUT / '本地回读.json', report)
    print(json.dumps(report, ensure_ascii=False))


def rehearse():
    from backup import Trial
    rows = verified_rows()
    index = OUT / '可移植清单.json'
    write_json(index, {'batch': BATCH, 'source_pin': PIN, 'objects': rows})
    route = f'2026-12-12/运控/{BATCH}/仿真/可移植清单.json'
    check(nas.path_for(route) == NASROOT + '/' + route, 'wrong DSM root')
    files = [(OBJECTS / r['object'], r['object']) for r in rows] + [(index, route)]
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        local = Path(td)
        result = delivery.deliver(Trial(local / 'disk'), files, local / 'trial_receipts',
                                  progress=lambda txt: print(txt.replace('远端', '本地演练')))
        check(result['state'] == 'verified' and result['uploaded'] == len(files), 'rehearsal failed')
        report = dict(batch=BATCH, state='offline_rehearsal_verified', remote_uploaded=False,
                      local_only=True, files_with_index=len(files), portable_sha256=ar.checksum(index),
                      total_bytes=result['total_bytes'], manifests=result['manifests'],
                      manifest_sha256=result['manifest_sha256'])
        write_json(OUT / '离线接口演练.json', report)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    actions = {'prepare': prepare, 'restore': restore, 'rehearse': rehearse, 'portable': portable}
    parser.add_argument('action', choices=actions)
    actions[parser.parse_args().action]()
