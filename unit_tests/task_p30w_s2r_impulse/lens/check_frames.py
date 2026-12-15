"""Check locator rows against archived sidecars and original JPEG bytes in place."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
from s2r_rgb.inputs import OLD, LIVE_RECORD, CAM

def verify():
    refs=defaultdict(list)
    with Path(__file__).with_name("正式").joinpath("帧索引.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row['camera'] not in CAM:
                raise ValueError("unexpected camera")
            root={'C':OLD,'D':LIVE_RECORD}[row['event'][0]]
            stem=root/'同步影像'/row['camera']/format(int(row['segment']),"07d")
            refs[stem].append(row)
    count=0
    for stem,rows in refs.items():
        meta=stem.with_suffix(".jsonl")
        video=stem.with_suffix(".mjpg")
        if any(p.resolve()!=p or not p.is_file() for p in (meta,video)):
            raise ValueError("nonlocal segment")
        with meta.open() as f:
            index=[json.loads(line) for line in f]
        with video.open("rb") as f:
            for row in rows:
                frame=index[int(row["idx"])]
                if (str(frame["sequence"])!=row["seq"] or str(frame["board_unix_ns"])!=row["board_ns"]):
                    raise ValueError("index mismatch")
                f.seek(frame["offset_bytes"])
                size=frame["length_bytes"]
                if not 4<=size<=8*1024*1024:
                    raise ValueError("invalid frame size")
                data=f.read(size)
                if (len(data)!=size or data[:2]!=b'\xff\xd8' or data[-2:]!=b'\xff\xd9'
                    or hashlib.sha256(data).hexdigest()!=row["sha256"]):
                    raise ValueError("JPEG digest mismatch")
                count+=1
    if count!=977:
        raise ValueError("frame count")
    print(f'PASS {count} JPEG digests from {len(refs)} original segments, exact index and board timestamps')
if __name__=="__main__":
    verify()
