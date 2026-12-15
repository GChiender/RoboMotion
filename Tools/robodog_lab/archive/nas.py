"""Offline archive path validation. No server, connection, or login."""
import re
from datetime import date

ROOT = "/offline/p30w"


def path_for(rel):
    parts = rel.split("/")
    if (
        len(parts) < 4
        or parts[1] not in ("运控", "图像")
        or date.fromisoformat(parts[0]).isoformat() != parts[0]
    ):
        raise ValueError("需要日期、类型、批次和文件名")
    if any(
        p in ("", ".", "..")
        or p != p.strip()
        or p.endswith(".")
        or re.search(r'[\x00-\x1f\x7f\\"%:*?<>|]', p)
        for p in parts
    ):
        raise ValueError("不允许的文件名或路径")
    return ROOT + "/" + rel
