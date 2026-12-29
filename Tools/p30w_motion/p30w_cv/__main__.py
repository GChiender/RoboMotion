"""Offline self-check only. No connection or actuation options."""

import json
from time import monotonic_ns, sleep
from .motion import Motion, ZERO


def wait_for(condition):
    end = monotonic_ns() + 1_000_000_000
    while not condition():
        if monotonic_ns() >= end:
            raise TimeoutError("local preview timed out")
        sleep(0.001)


def main():
    with Motion() as motion:
        motion.publish(1, monotonic_ns(), x=0.10, yaw=-0.18)
        wait_for(lambda: motion.snapshot().last)
        arc = motion.snapshot().last
        motion.stop()
        late = motion.publish(2, monotonic_ns(), x=0.1)
    stopped = motion.snapshot().last
    with Motion() as outage:
        outage.publish(1, monotonic_ns(), y=0.1)
        wait_for(lambda: outage.snapshot().closed)
    lost = outage.snapshot()
    if (
        arc.axes != (0.1, 0.0, -0.18)
        or stopped.axes != ZERO
        or late
        or lost.reason != "vision_timeout"
        or lost.last.axes != ZERO
    ):
        raise RuntimeError("local preview did not match the expected sequence")
    print(
        json.dumps(
            dict(
                mode="preview",
                arc=arc.axes,
                stop=stopped.axes,
                late_motion_accepted=late,
                timeout=lost.reason,
                first_local_us=(arc.returned_ns - arc.posted_ns) / 1000,
                zero_local_us=(stopped.returned_ns - stopped.posted_ns) / 1000,
            )
        )
    )


if __name__ == "__main__":
    main()
