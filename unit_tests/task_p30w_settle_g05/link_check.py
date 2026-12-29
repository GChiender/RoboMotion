"""Review links to local artifacts. External references are left alone."""

from pathlib import Path
from urllib.parse import unquote, urlsplit
import re

ROOT = Path(__file__).resolve().parent


def check(root=ROOT):
    refs, errors = 0, []
    files = sorted(root.glob("*.md"))
    for doc in files:
        for raw in re.findall(r"!?\[[^\]\n]*\]\(([^)\n]*)\)", doc.read_text()):
            parsed = urlsplit(raw)
            if parsed.scheme or not parsed.path:
                continue
            path = doc.parent / unquote(parsed.path)
            if not path.exists() or (path.is_file() and not path.stat().st_size):
                errors.append((doc.name, raw))
            refs += 1
    if errors or not refs:
        raise ValueError(errors or "no local links")
    print(f"{len(files)} documents and {refs} local references verified.")


if __name__ == "__main__":
    check()
