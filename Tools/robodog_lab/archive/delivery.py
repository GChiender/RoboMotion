"""Append-only delivery. Only the caller's two-method remote can access a server.

check(name) must read the entire object and return (byte_count, sha256), or None
for a definite absence. add(name, path) must exclusively create the destination.
A failed or ambiguous write is never retried in place. Invoke deliver again to
recheck every object before proceeding. Totals exclude the manifest attachments.
"""

from datetime import date, datetime, timezone
from hashlib import sha256
from pathlib import Path
import gzip
import json
import os
import re
import unicodedata
from uuid import uuid4

if __package__:
    from . import archive as ar
else:
    import archive as ar

MANIFEST = "归档清单-"
PRIVATE = re.compile(
    r"auth|credential|password|secret|token|private|id_rsa|id_ed25519|\.env|\.key|\.pem", re.I
)
BAD_PATH = re.compile(r'[\x00-\x1f\x7f\\:*?"<>|%]')


def _group(name):
    parts = name.split("/")
    if (
        len(parts) < 4
        or parts[1] not in ("运控", "图像")
        or date.fromisoformat(parts[0]).isoformat() != parts[0]
        or BAD_PATH.search(name)
        or PRIVATE.search(name)
        or any(
            not part
            or part.startswith((".", MANIFEST))
            or part.endswith((".", " "))
            or part != part.strip()
            for part in parts
        )
    ):
        raise ValueError(f"无效归档路径 {name!r}")
    return "/".join(parts[:3])


def _scan(path, sha):
    name = path.name.lower()
    if name.startswith(".") or PRIVATE.search(name):
        raise ValueError("疑似敏感文件名")
    if name.endswith(".tar.zst"):
        if __package__:
            from . import recordings
        else:
            import recordings
        if not recordings.trusted_package(path, sha):
            raise ValueError("历史压缩包未经复核")
        return
    if name.endswith((".tsv", ".files", ".txt.gz", ".err")) or re.fullmatch(
        r"j0(?:[0-5]\d|6[01])|p|补采清单", name
    ):
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rb") as stream:
            for line in stream:
                if ar.sensitive(line):
                    raise ValueError("清单或日志疑似含凭据")
        return
    ar.scan(path)
    if name == "telemetry.jsonl.gz":
        with gzip.open(path, "rb") as stream:
            for line in stream:
                row = json.loads(line)
                if (
                    not isinstance(row, list)
                    or len(row) != 4
                    or type(row[0]) is not int
                    or type(row[1]) is not int
                    or not isinstance(row[2], str)
                    or not isinstance(row[3], str)
                    or PRIVATE.search(row[2])
                    or "/login" in row[2].lower()
                    or ar.sensitive(row[2].encode())
                    or ar.sensitive(bytes.fromhex(row[3]))
                ):
                    raise ValueError("遥测格式异常或疑似含凭据")


def _version(path):
    info = ar.regular(path).stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _encode(data):
    return (
        json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
    ).encode()


def _create(path, data):
    ar.checked(path)
    with path.open("xb") as out:
        os.fchmod(out.fileno(), 0o600)
        out.write(data)
        out.flush()
        os.fsync(out.fileno())


def _match(remote, key, expected):
    actual = remote.check(key)
    if actual is None:
        return False
    if (
        not isinstance(actual, tuple)
        or len(actual) != 2
        or type(actual[0]) is not int
        or actual != expected
    ):
        raise ValueError(f"远端长度或 SHA256 不符，拒绝覆盖 {key}")
    return True


def deliver(remote, records, receipts: Path, progress=print):
    """Preflight all inputs and destinations, publish data, then manifests, then a receipt."""
    receipts = ar.checked(receipts)
    attachments = ar.checked(receipts / "清单")
    if not records:
        raise ValueError("没有待归档文件")
    if any(p.exists() and not p.is_dir() for p in (receipts, attachments)):
        raise ValueError("本地回执路径不是目录")
    sources, versions, expected, grouped = {}, {}, {}, {}
    keys = set()
    for number, (path, key) in enumerate(records, 1):
        group = _group(key)
        canonical = unicodedata.normalize("NFC", key).casefold()
        if canonical in keys:
            raise ValueError(f"归档目标重复 {key}")
        keys.add(canonical)
        if not path.is_absolute() or ".." in path.parts or path.is_relative_to(receipts):
            raise ValueError("源文件须为本地回执目录外的绝对路径")
        version = _version(path)
        sha = ar.checksum(path)
        _scan(path, sha)
        if number % 100 == 0:
            progress(f"正在预检本地文件 {number}/{len(records)}")
        sources[key], versions[key] = path, version
        expected[key] = version[2], sha
        grouped.setdefault(group, []).append(
            dict(路径=key[len(group) + 1 :], 字节数=version[2], SHA256=sha)
        )
    if any(str(parent) in keys for key in keys for parent in Path(key).parents):
        raise ValueError("归档文件路径与目录冲突")

    def unchanged(key, *, full=False):
        if (
            _version(sources[key]) != versions[key]
            or full
            and ar.checksum(sources[key]) != expected[key][1]
        ):
            raise ValueError(f"源文件发生变化 {key}")

    manifests = {}
    for group, rows in sorted(grouped.items()):
        day, kind, batch = group.split("/")
        raw = _encode(
            dict(
                版本=1,
                日期=day,
                类别=kind,
                批次=batch,
                文件=sorted(rows, key=lambda row: row["路径"]),
            )
        )
        sha = sha256(raw).hexdigest()
        key = f"{group}/{MANIFEST}{sha}.json"
        attachment = ar.checked(attachments / Path(key).name)
        if attachment.exists() and ar.checksum(attachment) != sha:
            raise ValueError("本地清单附件冲突")
        manifests[key], expected[key] = raw, (len(raw), sha)
    for key in sources:
        unchanged(key)
    progress(f"本地预检完成，共 {len(sources)} 个文件，{len(manifests)} 份清单")
    present = {key for key in sorted(expected) if _match(remote, key, expected[key])}
    progress(f"远端预检完成，已核对 {len(present)} 个已有对象")
    for key in sources:
        unchanged(key)

    def add(key, path):
        remote.add(key, path)
        if not _match(remote, key, expected[key]):
            raise ValueError(f"新增后回读缺失 {key}")

    for index, key in enumerate(sorted(sources), 1):
        if key not in present:
            unchanged(key, full=True)
            add(key, sources[key])
        if index % 50 == 0 or index == len(sources):
            progress(f"数据已核验 {index}/{len(sources)}")
    for key in sources:
        unchanged(key, full=True)
    receipts.mkdir(mode=0o700, parents=True, exist_ok=True)
    attachments.mkdir(mode=0o700, exist_ok=True)
    for key, raw in manifests.items():
        path = ar.checked(attachments / Path(key).name)
        if not path.exists():
            _create(path, raw)
        if ar.checksum(path) != expected[key][1]:
            raise ValueError("本地清单附件冲突")
        if key not in present:
            add(key, path)
    for key in sources:
        unchanged(key)
    index = {name: expected[name][1] for name in manifests}
    reused = len(present.intersection(sources))
    receipt = dict(
        state="verified",
        file_count=len(sources),
        total_bytes=sum(expected[k][0] for k in sources),
        uploaded=len(sources) - reused,
        reused=reused,
        manifest_count=len(manifests),
        verified_at=datetime.now(timezone.utc).isoformat(),
        manifests=index,
        manifest_sha256=sha256(_encode(index)).hexdigest(),
        source_deleted=False,
    )
    _create(receipts / (uuid4().hex + ".json"), _encode(receipt))
    return receipt
