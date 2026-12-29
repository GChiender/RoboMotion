"""Verify exact SDK content and a local decision trace. Never execute a supplied archive."""
import hashlib
import io
import json
from pathlib import Path
import sys
from zipfile import ZipFile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from package_sdk import build, FILES
from replay import trace


def verify(path):
    path = Path(path).absolute()
    expected = build()
    if path.resolve() != path or not path.is_file() or path.stat().st_size != len(expected):
        raise ValueError("invalid SDK file")
    data = path.read_bytes()
    if data != expected:
        raise ValueError("SDK differs from local build")
    names = ["__main__.py", *("p30w_cv/" + name for name in FILES)]
    with ZipFile(io.BytesIO(data)) as archive:
        if archive.namelist() != names or archive.testzip() is not None:
            raise ValueError("unexpected SDK contents")
    return dict(zip_sha256=hashlib.sha256(data).hexdigest(), bytes=len(data),
                files=len(names), source_replay=trace())


if __name__ == "__main__":
    print(json.dumps(verify(sys.argv[1])))
