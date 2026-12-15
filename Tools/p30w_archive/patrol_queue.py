"""Read-only queue audit shared by check-all and upload-all. No login or credential handling."""
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
import json
import tempfile

from backup import ar, delivery, nas, NASROOT, check
import patrol_bundle as patrol
import patrol_age as age

LEGACY_RAW = 'd0e09b052f5b3d649bf4d17c04b1e8b65b7be88b0da1a1aa1586e0c1889bb388'
BASELINE = 'da8327f2091ffd35825f035129694a7b112dd3b41bfbfe87354230b2c6ae6199'
BASELINE_TEST = 'c890817d59966ec7d98aa578580dc9735ad0203be504ab807ca2b08b8cb1d43c'
PATROL_TEST = '50e04027144760c45db632e30de780b969acb46fffe9ed8c1e31a6296428428d'
AGE_TEST = '2f7946e834cb26af6060bd7ffbb2a726fbf7ff2642b5ff88bbca6fed6b03f325'


def pin(path, digest):
    raw = ar.regular(path).read_bytes()
    check(sha256(raw).hexdigest() == digest, 'wrong pin ' + path.name)
    return raw


def unchanged(versions):
    for path, version in versions.items():
        check(delivery._version(path) == version, 'staged file changed ' + path.name)


def verify(rows, test):
    """Reproduce delivery v1 manifests before allowing any connection."""
    check(test['state'] == 'offline_rehearsal_verified' and test['remote_uploaded'] is False,
          'expected offline test')
    groups, versions, destinations = {}, {}, set()
    total = 0
    for path, key in rows:
        group = delivery._group(key)
        check(nas.ROOT == NASROOT and nas.path_for(key) == NASROOT + '/' + key, 'wrong root')
        check(key.casefold() not in destinations, 'duplicate destination')
        destinations.add(key.casefold())
        version = delivery._version(path)
        size, digest = version[2], ar.checksum(path)
        versions[path] = version
        groups.setdefault(group, []).append(dict(路径=key[len(group)+1:], 字节数=size, SHA256=digest))
        total += size
    manifests = {}
    for group, items in sorted(groups.items()):
        day, kind, batch = group.split('/')
        blob = dict(版本=1, 日期=day, 类别=kind, 批次=batch, 文件=sorted(items, key=lambda x: x['路径']))
        digest = sha256(delivery._encode(blob)).hexdigest()
        manifests[f'{group}/{delivery.MANIFEST}{digest}.json'] = digest
    check(manifests and test['manifests'] == manifests
          and test['manifest_sha256'] == sha256(delivery._encode(manifests)).hexdigest()
          and total == test['total_bytes'] and len(rows) == test.get('files_with_index', test.get('file_count')),
          'rehearsed manifest mismatch')
    unchanged(versions)
    return versions


def trial(folder, name, digest):
    test = json.loads(pin(folder / '离线接口演练.json', digest))
    check(test['batch'] == name and test['local_only'] is True, 'wrong rehearsal')
    return test


def patrol_rows():
    index = patrol.OUT / '可移植清单.json'
    data = json.loads(pin(index, patrol.PORTABLE_PIN))
    test = trial(patrol.OUT, patrol.BATCH, PATROL_TEST)
    check(data['batch'] == patrol.BATCH and data['source_pin'] == patrol.PIN
          and test['portable_sha256'] == patrol.PORTABLE_PIN, 'wrong Patrol30 inputs')
    files = patrol.inventory(patrol.OUT / 'SHA256SUMS')
    rows = []
    for item in data['objects']:
        rel = item['source']
        route = patrol.key(rel)
        check(route == item['object'] and files[rel] == item['sha256'], 'source mismatch')
        rows.append((patrol.OBJECTS / route, route))
    patrol.coverage(patrol.OBJECTS, {key for _, key in rows})
    rows.append((index, f'2026-12-12/运控/{patrol.BATCH}/仿真/可移植清单.json'))
    return patrol.OUT, rows, test


def age_rows(temp):
    test = trial(age.OUT, age.BATCH, AGE_TEST)
    check(test['source_pin'] == age.PIN, 'wrong age inputs')
    records = age.verify_manifest(age.OUT / 'SHA256SUMS')
    rows = [(age.OBJECTS / age.key(name), age.key(name)) for name in records]
    patrol.coverage(age.OBJECTS, {key for _, key in rows})
    manifest = temp / 'SHA256SUMS.txt'
    patrol.copy_once(age.OUT / 'SHA256SUMS', manifest, age.PIN)
    rows.append((manifest, age.key(manifest.name)))
    return age.OUT, rows, test


@contextmanager
def complete(originals):
    """Append exactly two pinned patrol batches after the existing sealed sessions."""
    root = originals[0][0]
    check(json.loads(pin(root / '本地只增回读.json', LEGACY_RAW)) == originals[0][2],
          'recording baseline changed')
    required = root / '仿真增量' / BASELINE
    tests = {folder: test for folder, rows, test in originals}
    check(required in tests and json.loads(pin(required / '本地只增回读.json', BASELINE_TEST)) == tests[required],
          'simulation baseline missing')
    with tempfile.TemporaryDirectory() as td:
        plans = [*originals, patrol_rows(), age_rows(Path(td))]
        result = []
        for folder, rows, test in plans:
            versions = verify(rows, test)
            result.append((folder, rows, test, versions))
            print('本机清单核对', folder.name, len(rows), '项', test['total_bytes'], '字节')
        yield result


class SealedTarget:
    """Limit each transfer to its preflighted keys and exact rehearsal manifests."""

    def __init__(self, target, rows, test, versions):
        self.target = target
        self.files = {key: source for source, key in rows}
        self.manifests = test['manifests']
        self.versions = versions
        self.checked = False
        self.missing = set()

    def check(self, key):
        check(key in self.files or key in self.manifests, 'unexpected transfer key')
        if not self.checked:
            unchanged(self.versions)
        result = self.target.check(key)
        self.checked = True
        if result is None:
            self.missing.add(key)
        else:
            self.missing.discard(key)
        return result

    def add(self, key, source):
        check(key in self.missing, 'target not confirmed absent')
        self.missing.remove(key)
        if key in self.files:
            check(self.files[key] == source and delivery._version(source) == self.versions[source],
                  'unexpected file or changed source')
        else:
            check(ar.checksum(source) == self.manifests[key], 'manifest changed')
        self.target.add(key, source)
