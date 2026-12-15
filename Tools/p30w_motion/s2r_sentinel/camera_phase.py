"""Audit archived D camera metadata, without importing board code or opening devices."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


SESSION = "手动双向三圈_20261212T100859Z"
NODES = ("video0", "video2")
COUNT = 5301
PIN = {
    "程序/board_uvc.py": "471680610e0d84e760b94104c247c7fb48dcec9cbeb7a8e41098baffb189c1b3",
    "程序/record_uvc.py": "fe9e19468ee02e7b012bd34f3d33d4aedfcaa1a075c181203d3f41dc26e8c289",
    "frames.jsonl": "78855fb9f81dace0fe9882860a2c59ae79de0fe6201cd8b5f64483190f0146d6",
    "full.jsonl": "d0b4eeab3649b4b8a344a781d7f74a3bcce1b940dc860840c72d59ad37f8d9ca",
    "SHA256SUMS": "c56a18a4375a4536ec706878b3b53aaea71c5f1bb5d011b41b529f85bc08dbd6",
}


def require(ok, what):
    if not ok:
        raise ValueError(what)


def flags(value):
    # Linux videodev2.h V4L2_BUF_FLAG_TIMESTAMP_MASK and TSTAMP_SRC_MASK
    clock = "monotonic" if value & 0xe000 == 0x2000 else "other"
    source = {0: "EOF", 0x10000: "SOE"}.get(value & 0x70000, "other")
    kind = "+".join(k for bit, k in ((8, "KEY"), (16, "P"), (32, "B")) if value & bit)
    return clock, source, kind or "none", bool(value & 64)


def residual(stamps, dequeues):
    require(len(stamps) == len(dequeues) > 0, "length mismatch")
    require(all(s <= d for s, d in zip(stamps, dequeues)), "negative dequeue delay")
    for values in (stamps, dequeues):
        require(all(a < b for a, b in zip(values, values[1:])), "clock regression")
    return [d - s for d, s in zip(dequeues, stamps[1:])] + [None]


def headers(data):
    """Check D-specific headers, including APP payloads. No decoded pixel claims."""
    require(data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9'), 'SOI/EOI')
    pos, tags = 2, []
    while pos + 4 <= len(data) - 2:
        k = data[pos+1]
        end = pos + 2 + int.from_bytes(data[pos+2:pos+4], 'big')
        require(data[pos] == 255 and pos+4 <= end <= len(data)-2, 'marker length')
        tags.append(k)
        body = data[pos+4:end]
        if k == 0xe0:
            require(body.startswith(b'AVI1'), 'APP0')
        elif k == 0xe1:
            require(body == bytes(6), 'APP1')
        elif k == 0xc0:
            require(body[:5] == bytes.fromhex('0802d00500'), 'SOF0 8 bit 720x1280')
        elif k == 0xda:
            require(all(tags.count(i) == 1 for i in (0xe0, 0xe1, 0xc0)), 'missing header')
            return bytes(tags).hex()
        else:
            require(k in (0xdb, 0xc4, 0xdd), 'unexpected JPEG marker')
        pos = end
    raise ValueError("missing SOS")


def check_index(index, raw, node, segment, idx, digest):
    s = raw["v4l2_mono_ns"]
    expected = dict(seq=raw["sequence"], camera=node, idx=idx, segment=segment,
                    v4l2_ns=s, board_ns=s+raw["clock_offset_ns"],
                    dequeue_ns=raw["board_dequeue_mono_ns"]-s,
                    host_ns=raw["host_rx_mono_ns"], uncertainty_ns=raw["clock_uncertainty_ns"],
                    sha256=digest)
    require(expected['board_ns'] == raw['board_unix_ns'], 'board clock')
    for k, v in expected.items():
        require(index[k] == v, f"{node} {segment} {idx} {k}")


def rows(path):
    with path.open(encoding="utf-8") as file:
        for line in file:
            yield json.loads(line)


def audit(path, node, index, pairs, source):
    meta = list(rows(path / "events.jsonl"))
    require([e["event"] for e in meta] == ["format", "stream_end", "recording_stopped"], "events")
    config = meta[0]
    require([config[k] for k in ("width","height","fourcc","fps_num","fps_den","epoch","node")]
            == [1280,720,"MJPG",10,1,1,node], "format")
    require(len(index) == COUNT, "catalog count")
    stamps, dq, hashes, records = [], [], set(), []
    patterns, bits, fields = Counter(), Counter(), set()
    for seg in range(1, 10):
        side = path / f"{seg:07d}.jsonl"
        source[f"{node}/{side.name}"] = sha256(side.read_bytes()).hexdigest()
        with side.with_suffix('.mjpg').open("rb") as file:
            for idx, raw in enumerate(rows(side)):
                seq = len(stamps)
                require((raw["sequence"],raw["epoch"],raw["boot_id"]) ==
                        (seq,1,config["boot_id"]), "sequence/epoch/boot")
                require(raw["offset_bytes"] == file.tell() and raw["jpeg_markers"], "index offset")
                size = raw["length_bytes"]
                require(0 < size <= 8*1024**2, "size")
                data = file.read(size)
                require(len(data) == size, "truncated frame")
                patterns[headers(data)] += 1
                digest = sha256(data).hexdigest()
                check_index(index[seq], raw, node, seg, idx, digest)
                pair = pairs[seq]
                views = {v['camera']: v['sha256'] for v in pair['views']}
                require(len(pair['views']) == 2 and views[node] == digest, "pair mismatch")
                value = raw["v4l2_flags"]
                bits[hex(value)] += 1
                clock, source_flag, kind, error = flags(value)
                require(clock == "monotonic" and not error and raw['v4l2_mono_ns'] % 1000 == 0, "clock/flag")
                fields.update(raw)
                stamps.append(raw['v4l2_mono_ns'])
                dq.append(raw['board_dequeue_mono_ns'])
                records.append(dict(camera=node,sequence=seq,segment=seg,idx=idx,region=pair['region'],
                                    flags=hex(value),stamp_source=source_flag,frame_flag=kind,
                                    bytes=size,repeated=int(digest in hashes),delay_ns=dq[-1]-stamps[-1]))
                hashes.add(digest)
            require(not file.read(1), "unindexed tail")
    require(len(stamps) == COUNT, "frame count")
    for i, r in enumerate(residual(stamps, dq)):
        records[i].update(next_period_ns=stamps[i+1]-stamps[i] if r is not None else None,
                          dq_minus_next_ns=r)
    detail = dict(flags=bits,markers=patterns,fields=sorted(fields),unique=len(hashes),
                  terminal_event=meta[1]["event"], first_delay_ns=dq[0]-stamps[0])
    return config["boot_id"], records, hashes, np.array(stamps), np.array(dq), detail


def dist(values):
    return dict(zip(("min","p05","median","p95","p99","max"),
                    np.percentile(values/1e6, [0,5,50,95,99,100]).round(7).tolist()))


def stats(node, records, s, d):
    delay = d-s
    for scope in ("all","after_first","main"):
        idx = np.array([i for i,row in enumerate(records) if scope == "all" or
                        (scope == "after_first" and i > 0) or (scope == "main" and row["region"] == scope)])
        keep = set(idx)
        links = np.array([i for i in idx if i+1 in keep])
        p = (s[links+1]-s[links])
        r = delay[links]-p
        out = dict(camera=node,scope=scope,frames=len(idx),links=len(links),
                   negative=int(sum(r < 0)),within_1ms=int(sum(abs(r)<=1e6)),
                   period_over_102ms=int(sum(p>102e6)),effective_hz=round(1e9/p.mean(),6))
        for k, array in (("delay",delay[idx]),("period",p),("dq_minus_next",r)):
            out.update({f"{k}_{q}_ms":v for q,v in dist(array).items()})
        yield out


def save(path, data):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


def run(workspace, out):
    root = workspace / "实验"
    images = root / "P30W_运动采集" / SESSION / "同步影像"
    catalog = root / "P30W_仿真训练" / SESSION / "视觉/本台图像时序01"
    sources = dict(PIN)
    for name, digest in PIN.items():
        path = (images if "/" in name else catalog) / name
        require(sha256(path.read_bytes()).hexdigest() == digest, name)
    frames = list(rows(catalog / "frames.jsonl"))
    pairs = list(rows(catalog / "full.jsonl"))
    require(len(frames) == 2*COUNT and [x['seq'] for x in pairs] == list(range(COUNT)), "catalog")
    notes = dict(session=SESSION, sha256=sources)
    details, summary, per_cam = [], [], []
    for node in NODES:
        boot, records, hashes, s, d, info = audit(images/node, node,
            [x for x in frames if x["camera"] == node], pairs, sources)
        notes[node] = info
        details.extend(records)
        summary.extend(stats(node, records, s, d))
        per_cam.append((boot, hashes, s, d))
        # Same non-startup subset for both correlations.
        intervals = np.diff(s)
        delay = (d-s)[2:-1]
        info["corr_previous_next"] = [round(np.corrcoef(delay, x)[0,1], 6)
                                      for x in (intervals[1:-1], intervals[2:])]
        info["over_102ms_spacing"] = Counter(map(int, np.diff(np.flatnonzero(intervals[1:]>102e6))))
        sources[f"{node}/events.jsonl"] = sha256((images/node/"events.jsonl").read_bytes()).hexdigest()
    (b0,h0,s0,d0), (b2,h2,s2,d2) = per_cam
    require(b0 == b2, "different boots")
    skew, release = s0-s2, d0-d2
    notes.update(common_payloads=len(h0 & h2), stamp_skew_ms=dist(skew), dq_skew_ms=dist(release),
                 dq_reversal=int(sum(release<0)), stamp_modes_rounded_ms=Counter(map(int,np.rint(skew/1e6))),
                 min_abs_neighbor_ms=float(min(min(abs(s0[:-1]-s2[1:])),min(abs(s2[:-1]-s0[1:])))/1e6))
    phase = [dict(sequence=i,region=p["region"],stamp_0_minus_2_ns=skew[i],
                  dequeue_0_minus_2_ns=release[i]) for i,p in enumerate(pairs)]
    out.mkdir(parents=True,exist_ok=True)
    save(out/"逐帧.csv",details)
    save(out/"双路相位.csv",phase)
    save(out/"统计.csv",summary)
    with (out/"来源.json").open("x",encoding="utf-8") as file:
        json.dump(notes,file,ensure_ascii=False,indent=2,sort_keys=True)
        file.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workspace",type=Path)
    parser.add_argument("out",type=Path)
    args = parser.parse_args()
    run(args.workspace,args.out)
