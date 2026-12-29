"""Build a deterministic, importable zip from the runtime allowlist."""

from hashlib import sha256
from io import BytesIO
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2] / "Tools/p30w_motion/p30w_cv"
FILES = ("__init__.py", "__main__.py", "motion.py", "brain.py", "latentos.py", "README.md")


def build():
    stream = BytesIO()
    with ZipFile(stream, "w", compression=ZIP_DEFLATED) as z:
        z.writestr(
            ZipInfo("__main__.py"), b"from p30w_cv.__main__ import main\nmain()\n", ZIP_DEFLATED
        )
        for name in FILES:
            path = ROOT / name
            if path.resolve() != path or not path.is_file():
                raise ValueError(f"missing SDK file {name}")
            z.writestr(ZipInfo(f"p30w_cv/{name}"), path.read_bytes(), ZIP_DEFLATED)
    return stream.getvalue()


def publish(out):
    """Only publish into an absent path. Equal archives are reused by content."""
    import os
    from tempfile import NamedTemporaryFile

    out = Path(out).absolute()
    if out.resolve() != out or out.is_symlink():
        raise ValueError("refuse linked output")
    data = build()
    out.parent.mkdir(parents=True, exist_ok=True)
    if not out.exists():
        with NamedTemporaryFile(dir=out.parent) as draft:
            draft.write(data)
            draft.flush()
            os.fsync(draft.fileno())
            if Path(draft.name).read_bytes() != data:
                raise OSError("temporary archive verification failed")
            try:
                os.link(draft.name, out)
            except FileExistsError:
                pass  # another writer won; verify its bytes before returning
    if out.is_symlink() or out.resolve() != out or not out.is_file() or out.read_bytes() != data:
        raise FileExistsError("output differs or is unsafe")
    return sha256(data).hexdigest()


if __name__ == "__main__":
    out = Path(sys.argv[1])
    print(f"{publish(out)}  {out}")
