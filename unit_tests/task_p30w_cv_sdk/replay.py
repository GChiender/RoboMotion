"""Synthetic final decisions only. Never loads a recording, device or transport."""
import json
from pathlib import Path
import sys
from time import monotonic_ns, sleep

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sdk_fixture import MemoryLink


def decision(frame):
    blocked = frame == 846
    return dict(
        kind="frame", frame=frame, received_ns=monotonic_ns(), latency_ns=0,
        command="STOP" if blocked else "ADVANCE", reason="occupied" if blocked else "clear",
        door=None, visit=None, effects=["STOP"] if blocked else [], late=False,
    )


def trace():
    link = MemoryLink()
    with link.motion() as motion:
        first = decision(845)
        accepted = [motion.submit(first, forward=.1)]
        deadline = monotonic_ns() + 1_000_000_000
        while not motion.snapshot().last:
            if monotonic_ns() >= deadline:
                raise TimeoutError("first local receipt")
            sleep(.001)
        receipt = motion.snapshot().last
        if receipt.frame != 845 or receipt.capture_ns != first["received_ns"] or receipt.axes != (.1,0,0):
            raise RuntimeError("bad initial request")
        stop = decision(846)
        accepted.append(motion.submit(stop, forward=.1))
        for i in (847,848):
            accepted.append(motion.submit(decision(i), forward=.1))
    result = motion.snapshot()
    rows = link.samples
    if (accepted != [True, False, False, False] or not result.closed or result.reason != "stop"
            or result.error or result.zero_failed or result.last.frame != 846
            or result.last.capture_ns != stop["received_ns"] or len(rows) < 2
            or any(a[0] > b[0] for a,b in zip(rows,rows[1:]))
            or any(v != (.1,0,0) for _,v in rows[:-1]) or rows[-1][1] != (0,0,0)):
        raise RuntimeError("incorrect local stop sequence")
    return dict(mode="synthetic", accepted=accepted, terminal_frame=result.last.frame,
                samples=[v for _, v in rows])


if __name__ == "__main__":
    print(json.dumps(trace()))
