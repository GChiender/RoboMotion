"""Strict, signed validity margins in nanoseconds. Zero is still on time."""
import json

TTL = 250_000_000


def queue(start, stamp, uncertainty, service):
    rows = []
    end = deadline = None
    for rx, ts, delta, cost in zip(start, stamp, uncertainty, service, strict=True):
        if rx < ts or cost <= 0 or delta < 0:
            raise ValueError("unphysical timing")
        begin = max(rx, end) if end is not None else rx
        end = begin + cost
        previous = deadline - end if deadline is not None else None
        deadline = ts + TTL - delta
        rows.append((end, begin - rx, deadline - end, previous))
    return rows


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      default=lambda x: x.tolist(), separators=(",", ":"))


def same(a, b):
    return canonical(a) == canonical(b)
