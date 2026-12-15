"""Append-only second patrol batch. Local file transport only, independent of prior outputs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patrol_bundle import ROOT, NASROOT, ar, nas, check, copy_once, coverage, inspect, publish_file, write_json
from backup import Trial, delivery

BATCH = '采样时差_巡检36_01'
SOURCE = ROOT / BATCH
OUT = ROOT / ('归档_' + BATCH)
OBJECTS = OUT / '候选数据'
RESTORE = OUT / '独立回读'
PIN = '7f414cd597131f7bf4107f019277ba5eb731b349e64da4cf0434e613034848fd'
IDS = {f'P{i:02}' for i in range(1, 37)}
IMAGES = {f'{s}-{j}.png' for s in IDS for j in range(1, 4)}


def expected(images):
    check(images <= IMAGES, 'unexpected image')
    return images | {'controller.json', 'results.json'} | {
        f'{s}.{ext}' for s in IDS for ext in ('json', 'json.gz', 'npz')}


def key(name):
    check(name in expected(IMAGES) or name == 'SHA256SUMS.txt', 'unexpected asset')
    group = '图像' if name.endswith('.png') else '运控'
    if name.endswith('.json.gz'):
        name = name[:-8] + '.jsonl.gz'
    route = f'2026-12-12/{group}/{BATCH}/仿真/{name}'
    delivery._group(route)
    check(nas.ROOT == NASROOT and nas.path_for(route) == NASROOT + '/' + route, 'wrong DSM root')
    return route


def verify_manifest(file):
    raw = ar.regular(file).read_bytes()
    check(hashlib.sha256(raw).hexdigest() == PIN, 'wrong sealed inventory')
    data = {line[66:]: line[:64] for line in raw.decode().splitlines()}
    check(data.keys() == expected(IMAGES), 'incomplete set')
    return data


def audit(root):
    rows = json.loads(ar.regular(root / 'results.json').read_text())
    check(len(rows) == 36 and {r['id'] for r in rows} == IDS, 'incomplete run list')
    images = set()
    for row in rows:
        scene = row['id']
        check(json.loads(ar.regular(root / (scene + '.json')).read_text()) == row, 'scene mismatch')
        for frame in row['images']:
            name = frame['file']
            check(name == f"{scene}-{frame['station']}.png" and name not in images, 'bad frame')
            images.add(name)
    coverage(root, expected(images))
    return len(rows), len(images)


def prepare():
    ar.guard(ar.checked(SOURCE), ar.checked(OUT))
    audit(SOURCE)
    raw = ''.join(f'{ar.checksum(SOURCE / n)}  {n}\n' for n in sorted(expected(IMAGES))).encode()
    check(hashlib.sha256(raw).hexdigest() == PIN, 'sealed inputs changed')
    OUT.mkdir(mode=0o700, parents=True, exist_ok=True)
    publish_file(OUT / 'SHA256SUMS', lambda fp: fp.write(raw))
    for name, digest in verify_manifest(OUT / 'SHA256SUMS').items():
        inspect(SOURCE / name)
        copy_once(SOURCE / name, OBJECTS / key(name), digest)
    print('本机封存', BATCH, PIN)


def restore():
    records = verify_manifest(OUT / 'SHA256SUMS')
    coverage(OBJECTS, {key(n) for n in records})
    total = 0
    for name, digest in records.items():
        obj = OBJECTS / key(name)
        check(ar.checksum(obj) == digest, 'candidate changed')
        copy_once(obj, RESTORE / name, digest)
        total += obj.stat().st_size
    scenes, images = audit(RESTORE)
    receipt = dict(batch=BATCH, sha256=PIN, local_only=True, remote_uploaded=False, bytes=total,
                   scenes=scenes, images=images, traces=len(IDS), arrays=len(IDS), files=len(records))
    write_json(OUT / '本地回读.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


def rehearse():
    records = verify_manifest(OUT / 'SHA256SUMS')
    coverage(OBJECTS, {key(n) for n in records})
    rows = []
    for name, digest in records.items():
        obj = OBJECTS / key(name)
        check(ar.checksum(obj) == digest, 'candidate changed')
        rows.append((obj, key(name)))
    with tempfile.TemporaryDirectory(dir=OUT) as td:
        root = Path(td)
        manifest = root / 'SHA256SUMS.txt'
        copy_once(OUT / 'SHA256SUMS', manifest, PIN)
        rows.append((manifest, key(manifest.name)))
        result = delivery.deliver(Trial(root / 'disk'), rows, root / 'receipts',
                                  progress=lambda txt: print(txt.replace('远端', '本地演练')))
        check(result['state'] == 'verified' and result['uploaded'] == len(rows), 'rehearsal failed')
        report = dict(batch=BATCH, state='offline_rehearsal_verified', local_only=True, remote_uploaded=False,
                      files_with_index=len(rows), total_bytes=result['total_bytes'], source_pin=PIN,
                      manifests=result['manifests'], manifest_sha256=result['manifest_sha256'])
        write_json(OUT / '离线接口演练.json', report)
        print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    commands = {'prepare': prepare, 'restore': restore, 'rehearse': rehearse}
    parser.add_argument('action', choices=commands)
    commands[parser.parse_args().action]()
