"""Prepare only this sealed simulation subtree for the existing append-only queue."""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'p30w_archive'))
import backup as b

MANIFEST = 'ea28e1a4b87cc469aefa0a0a4e59c43c72aa0e80bb757010736ae882a6702764'


def freeze():
    base = b.ar.checked(b.ROOT.parent)
    root = b.ar.checked(base / '视觉/交付余量01')
    manifest = b.ar.regular(root / 'SHA256SUMS')
    b.check(b.ar.checksum(manifest) == MANIFEST, 'manifest')
    expected = {manifest: MANIFEST}
    for line in manifest.read_text().splitlines():
        digest, rel = line.split('  ', 1)
        item = root / rel
        b.check(item.is_relative_to(root) and '..' not in item.parts and item not in expected, 'bad entry')
        expected[item] = digest
    found = [p for p in sorted(root.rglob('*')) if not b.ar.checked(p).is_dir()]
    b.check(len(found) == 1446 and set(found) == set(expected), 'coverage')
    files = []
    for source in found:
        b.ar.regular(source)
        rel = source.relative_to(base).as_posix()
        digest = b.ar.checksum(source)
        b.check(digest == expected[source], 'checksum')
        key = b.sim_key(rel, digest)
        obj = b.ar.checked(b.frozen(key))
        if not obj.exists():
            b.inspect_sim(source)
            with source.open('rb') as src:
                b.publish_file(obj, lambda dst: shutil.copyfileobj(src, dst, 1024*1024))
        b.check(b.ar.checksum(obj) == digest and b.ar.checksum(source) == digest, 'changed')
        files.append(dict(source=rel, destination=key, sha256=digest, bytes=obj.stat().st_size))
    index = dict(run_id=b.RUN, capture_id=b.CAP, files=files)
    version = b.data_version(index)
    dst = b.ar.checked(b.ROOT / '仿真增量' / version)
    if not dst.exists():
        with tempfile.TemporaryDirectory(dir=b.ROOT) as tmp:
            part = Path(tmp) / version
            part.mkdir(mode=0o700)
            b.write_json(part / '仿真索引.json', index)
            rows = b.sim_rows(part)
            b.preview(part, rows)
            b.audited(part, rows)
            b.check(not dst.exists() and not dst.is_symlink(), 'collision')
            part.rename(dst)
    rows = b.sim_rows(dst)
    b.audited(dst, rows)
    print(version, len(files), len(rows)-1)


if __name__ == '__main__':
    freeze()
