"""Pacing uses host time. Dynamics and watchdog logic use the original 20 ms ticks."""

RATES = (0.5, 1, 2, 4, 8, 16)
SPEEDS = (0.15, 0.25, 0.35)
LINEAR = tuple(i / 100 for i in range(101))
OTHER_MAX = 0.35
ANGULAR = tuple(i / 100 for i in range(71))
_LEGACY = object()
ZERO = (0.0, 0.0, 0.0)


def vector(key, speed, yaw=_LEGACY):
    if type(speed) not in (float, int) or speed not in LINEAR:
        raise ValueError("speed")
    if yaw is _LEGACY and key == "w":
        yaw = 0.0
    if yaw is _LEGACY:
        # Previously exported one-knob clients send only the three original presets.
        if speed not in SPEEDS:
            raise ValueError("legacy preset")
        yaw = 2 * speed
    if type(yaw) not in (float, int) or yaw not in ANGULAR:
        raise ValueError("speed")
    if not isinstance(key, str) or len(key) not in (1, 2):
        raise ValueError("direction")
    # Each renewal carries the entire command. Never inherit an old yaw rate.
    movement = [k for k in key if k in "wasd"]
    rotation = [k for k in key if k in "qe"]
    if (
        len(movement) + len(rotation) != len(key)
        or len(movement) > 1
        or len(rotation) > 1
    ):
        raise ValueError("direction")
    if "w" not in key:
        speed = min(speed, OTHER_MAX)
    return (
        speed * (("w" in key) - ("s" in key)),
        speed * (("a" in key) - ("d" in key)),
        yaw * (("q" in key) - ("e" in key)),
    )


class Gate:
    def __init__(self):
        self.run = False
        self.rate = 1
        self.pending = 0
        self.next = self.alive = self.until = 0.0
        self.command = ZERO

    def update(self, op, now, *, value=None, key=None, yaw=_LEGACY):
        if op == "rate":
            if type(value) not in (float, int) or value not in RATES:
                raise ValueError("rate")
            self.rate = value
        elif op == "play":
            self.next = now
            self.run = True
        elif op == "drive":
            self.command = vector(key, value, yaw)
            self.until = now + 0.35
            if not self.run:
                self.next = now
            self.run = True
        elif op == "zero":
            self.command = ZERO
        elif op in ("pause", "step"):
            self.run = False
            self.pending = int(op == "step")
            self.command = ZERO
        elif op != "heartbeat":
            raise ValueError("operation")
        self.alive = now

    def request(self, now):
        return self.command if self.run and now < self.until else ZERO

    def permit(self, now):
        if now - self.alive > 2:
            self.update("pause", now)
        if not self.run:
            if not self.pending:
                return False
            self.pending = 0
            return True
        if now < self.next:
            return False
        self.next = max(self.next + 0.02 / self.rate, now - 0.02)
        return True
