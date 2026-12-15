"""Local, append-only fifth simulation increment. Only the Trial transport is used."""
import fcntl
import hashlib
import json
import os
import re
import shutil
import tempfile
from pathlib import Path

from s2r_reserve.delta import b

ROOT = Path('视觉/突现制动01')
INDEX = '仿真索引.json'
RECEIPT = '本地只增回读.json'
PLAN = '待传清单.json'
SUMS = 'SHA256SUMS'
sha = b.ar.checksum
check = b.check


def _directory(path):
    p = b.ar.checked(path)
    check(p.is_dir(), 'directory required')
    return p


def _inventory(root, digest):
    manifest = root / SUMS
    check(sha(manifest) == digest, 'wrong manifest')
    expected = {manifest: digest}
    for line in manifest.read_text().splitlines():
        value, name = line.split('  ', 1)
        rel = Path(name)
        check(not rel.is_absolute() and '..' not in rel.parts and rel.as_posix() == name
              and root / rel not in expected, 'invalid manifest entry')
        expected[root / rel] = value
    found = {}
    for p in sorted(root.rglob('*')):
        if b.ar.checked(p).is_dir():
            continue
        check(p in expected and sha(p) == expected[p], 'unsealed file ' + p.name)
        found[p] = expected[p]
    check(len(found) > 1 and found == expected, 'incomplete manifest')
    return found


def _key(rel, digest):
    p = Path(rel)
    check(p.is_relative_to(ROOT) and '..' not in p.parts and rel == p.as_posix()
          and (p.suffix in {'.md', '.csv', '.json', '.jsonl', '.npz'}
               or re.fullmatch('station[123][.]png', p.name) or p == ROOT / SUMS),
          'unapproved source')
    return b.sim_key(rel, digest)


def _sources(backup, digest):
    root = _directory(backup.parent / ROOT)
    b.ar.guard(root, backup)
    sources = _inventory(root, digest)
    rows = []
    for p, h in sources.items():
        rel = p.relative_to(backup.parent).as_posix()
        key = _key(rel, h)
        try:
            b.inspect_sim(p)
        except ValueError as exc:
            raise ValueError('inspection failed ' + rel) from exc
        rows.append(dict(source=rel, destination=key, sha256=h, bytes=p.stat().st_size))
    return dict(run_id=b.RUN, capture_id=b.CAP, files=rows)


def _records(backup, folder):
    """Recreate the original sim_rows layout under an explicit, isolated store."""
    manifest = b.ar.regular(folder / INDEX)
    index = json.loads(manifest.read_text())
    check(index['capture_id'] == b.CAP and index['run_id'] == b.RUN
          and b.data_version(index) == folder.name, 'wrong index')
    objects = {}
    names = set()
    for row in index['files']:
        key = _key(row['source'], row['sha256'])
        check(row['source'] not in names and row['destination'] == key, 'duplicate or invalid source')
        names.add(row['source'])
        obj = backup / '.仿真对象' / Path(key).name
        check(sha(obj) == row['sha256'] and obj.stat().st_size == row['bytes'], 'object changed')
        objects[key] = obj
    check(len(names) > 1 and (ROOT / SUMS).as_posix() in names, 'manifest required')
    rows = [(p, key) for key, p in sorted(objects.items())]
    rows.append((manifest, b.route('索引/' + folder.name + '/' + INDEX, '仿真')))
    return index['files'], rows


def _manifests(folder):
    """Recompute delivery attachment names from the independently audited plan."""
    plan = json.loads(b.ar.regular(folder / PLAN).read_text())
    grouped = {}
    for entry in plan['entries']:
        key = entry['relative_to_authorized_root']
        group = b.delivery._group(key)
        grouped.setdefault(group, []).append(
            dict(路径=key[len(group) + 1:], 字节数=entry['bytes'], SHA256=entry['sha256']))
    result = {}
    for group, rows in grouped.items():
        day, kind, batch = group.split('/')
        digest = b.data_version(dict(版本=1, 日期=day, 类别=kind, 批次=batch,
                                     文件=sorted(rows, key=lambda row: row['路径'])))
        result[f'{group}/{b.delivery.MANIFEST}{digest}.json'] = digest
    return result


def _audit(backup, folder):
    items, rows = _records(backup, folder)
    _, _, result = b.audited(folder, rows)
    check(result['remote_uploaded'] is False and result['file_count'] == len(rows)
          and result['total_bytes'] == sum(p.stat().st_size for p, _ in rows)
          and result['manifests'] == _manifests(folder)
          and result['manifest_sha256'] == b.data_version(result['manifests']),
          'inconsistent trial')
    digest = next(v['sha256'] for v in items if v['source'] == (ROOT / SUMS).as_posix())
    return dict(version=folder.name, manifest_sha256=digest,
                local_receipt=str(folder / RECEIPT), index_sha256=sha(folder / INDEX),
                receipt_sha256=sha(folder / RECEIPT), plan_sha256=sha(folder / PLAN),
                new_paths=len(items), unique_objects=len(rows) - 1, remote_uploaded=False,
                local_bytes_including_index=result['total_bytes']), items


def _preview(backup, folder):
    """Same local Trial protocol as backup.preview, with a caller-owned temp area."""
    _, rows = _records(backup, folder)
    b.write_json(folder / PLAN, b.attest(rows))
    with tempfile.TemporaryDirectory(dir=backup) as tmp:
        local = Path(tmp)
        report = b.delivery.deliver(b.Trial(local / 'storage'), rows, local / 'trial',
                                    progress=lambda _: None)
        check(report['uploaded'] == len(rows) and report['state'] == 'verified', 'trial failed')
        summary = dict(state='offline_rehearsal_verified', remote_uploaded=False,
                       expected_plan_sha256=sha(folder / PLAN),
                       **{k: report[k] for k in ('file_count', 'total_bytes', 'manifests', 'manifest_sha256')})
        b.write_json(folder / RECEIPT, summary)


def _copy_verified(src, stream, expected):
    """Reject stale bytes inside the unpublished temp file before linking."""
    digest = hashlib.sha256()
    with src.open('rb') as reader:
        for block in iter(lambda: reader.read(1024 * 1024), b''):
            digest.update(block)
            stream.write(block)
    check(digest.hexdigest() == expected, 'input changed at publication')


def _publish(backup, index, manifest_sha):
    dst = b.ar.checked(backup / '仿真增量' / b.data_version(index))
    if not dst.exists():
        dst.parent.mkdir(mode=0o700, exist_ok=True)
        objects = b.ar.checked(backup / '.仿真对象')
        objects.mkdir(mode=0o700, exist_ok=True)
        for row in index['files']:
            obj = b.ar.checked(objects / Path(row['destination']).name)
            if not obj.exists():
                src = b.ar.regular(backup.parent / row['source'])
                b.publish_file(obj, lambda stream: _copy_verified(src, stream, row['sha256']))
            check(sha(obj) == row['sha256'], 'refusing to replace object')
        with tempfile.TemporaryDirectory(dir=backup) as tmp:
            part = Path(tmp) / dst.name
            part.mkdir(mode=0o700)
            b.write_json(part / INDEX, index)
            _preview(backup, part)
            _audit(backup, part)
            _inventory(backup.parent / ROOT, manifest_sha)
            check(not dst.exists() and not dst.is_symlink(), 'version collision')
            part.rename(dst)
    note, items = _audit(backup, _directory(dst))
    check(items == index['files'] and note['manifest_sha256'] == manifest_sha, 'index mismatch')
    return note


def freeze(backup, manifest_sha):
    """Seal only ROOT below backup.parent. Replays verify existing objects and receipts."""
    backup = _directory(backup)
    fd = os.open(backup, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        return _publish(backup, _sources(backup, manifest_sha), manifest_sha)
    finally:
        os.close(fd)


def _open(backup, out, anchor):
    backup, out = _directory(backup), _directory(out)
    b.ar.guard(out, backup)
    b.ar.guard(out, backup.parent / ROOT)
    check(not any(out.iterdir()), 'empty directory required')
    check(isinstance(anchor, dict) and isinstance(anchor.get('version'), str)
          and re.fullmatch('[0-9a-f]{64}', anchor['version']), 'invalid version')
    folder = _directory(backup / '仿真增量' / anchor['version'])
    for key, name in (('index_sha256', INDEX), ('plan_sha256', PLAN), ('receipt_sha256', RECEIPT)):
        check(sha(folder / name) == anchor.get(key), 'damaged ' + name)
    note, items = _audit(backup, folder)
    for k, v in note.items():
        if k != 'local_receipt':  # the backup can move to another local path
            check(anchor.get(k) == v and type(anchor[k]) is type(v), 'anchor mismatch ' + k)
    return backup, out, note, items


def _copy(backup, out, note, items):
    for row in items:
        src = b.ar.regular(backup / '.仿真对象' / Path(row['destination']).name)
        dst = b.ar.checked(out / row['source'])
        check(dst.is_relative_to(out / ROOT), 'unexpected destination')
        dst.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with src.open('rb') as reader, dst.open('xb') as writer:
            shutil.copyfileobj(reader, writer, 1024 * 1024)
        check(dst.stat().st_size == row['bytes'] and sha(dst) == row['sha256'], 'copy changed')
    found = _inventory(out / ROOT, note['manifest_sha256'])
    check(len(found) == len(items), 'restored count')
    note.update(restored_paths=len(found), restored_trees=1, rebuilt_pages=0)
    return note


def materialize(backup, out, anchor):
    """Verify and restore just the increment to a caller-owned blank directory."""
    return _copy(*_open(backup, out, anchor))


def recover(backup, out, anchor):
    """Expand all five versions. Caller builds this version's new pages and SQL."""
    from s2r_reserve import restore as reserve
    backup, out, note, items = _open(backup, out, anchor)
    visible = reserve.previous
    crossing = visible.prior
    base = crossing.base
    base.restore(backup, out)
    a = crossing.delta(backup, out, out / 'full.sqlite3')
    c = visible.delta(backup, out, out / 'crossing.sqlite3')
    d = reserve.delta(backup, out, out / 'visible.sqlite3')
    previous = sum(base.SIZES) + sum(part['new_paths'] for part in (a, c, d))
    check(previous == 36454 == d['files'] and d['sqlite_sha256'] == reserve.SQLITE,
          'prior versions')
    _copy(backup, out, note, items)
    note.update(previous_versions=[base.VERSION, crossing.VERSION, visible.VERSION, reserve.VERSION],
                previous_sqlite_sha256=reserve.SQLITE, restored_trees=len(base.SIZES) + 4,
                restored_paths=previous + note['new_paths'], rebuilt_pages=7)
    return note


def main():
    import argparse
    import contextlib
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('freeze', 'materialize', 'recover'):
        sub = actions.add_parser(name)
        sub.add_argument('backup', type=Path)
        if name == 'freeze':
            sub.add_argument('manifest_sha256')
        else:
            sub.add_argument('out', type=Path)
            sub.add_argument('anchor', type=Path)
        sub.add_argument('--report', type=Path)
    args = parser.parse_args()
    if args.report:
        f = b.ar.checked(args.report)
        check(not f.exists(), 'report exists')
        b.ar.guard(f, b.ar.checked(args.backup), b.ar.checked(args.backup).parent / ROOT)
        if args.action != 'freeze':
            b.ar.guard(f, b.ar.checked(args.out))
    if args.action == 'freeze':
        result = freeze(args.backup, args.manifest_sha256)
    else:
        action = recover if args.action == 'recover' else materialize
        with contextlib.redirect_stdout(sys.stderr):
            result = action(args.backup, args.out, json.loads(b.ar.regular(args.anchor).read_text()))
    if args.report:
        b.write_json(f, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    os.umask(0o077)
    main()
