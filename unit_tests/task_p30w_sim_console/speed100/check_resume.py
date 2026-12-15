"""Check the previous window, all old records, and all current CSV bytes after upgrade."""

import json
import sys
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

src = Path(sys.argv[1])
url = "http://127.0.0.1:" + sys.argv[2]
direct = build_opener(ProxyHandler({}))
before = json.loads((src / "暂停.json").read_bytes())
after = json.load(direct.open(url + "/state", timeout=5))
a = before["frame"].pop("turns")
b = after["frame"].pop("turns")
assert before == after and a == b[-len(a) :] and len(b) == 11
assert (
    direct.open(url + "/download/1", timeout=15).read()
    == (src / "轨迹.csv").read_bytes()
)
print(
    "P44 paused",
    after["frame"]["ms"],
    "ms, state and CSV identical, previous turns",
    len(a),
    "recovered",
    len(b),
)
