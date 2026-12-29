"""In-memory feedback only. No vendor package or network stack."""
from dataclasses import replace
from time import monotonic_ns, time_ns

from Tools.p30w_motion.p30w_cv import BoardState, Limits, P30W, PreviewBuffer

CAP = Limits(0.25, 0.12, 0.2, 0.18)


class MemoryLink:
    def __init__(self):
        self.buffer = PreviewBuffer()
        self.override = {}

    @property
    def samples(self):
        return self.buffer.samples()

    @property
    def echo(self):
        rows = self.samples
        return rows[-1][1] if rows else (0.,0.,0.)

    def emit(self):
        if not self.override.get("silence"):
            self.buffer.acknowledge(time_ns(), self.override.get("selected", self.echo))

    def read(self):
        self.emit()
        state = BoardState(epoch="fixture-1", sample_ns=monotonic_ns(), group="locomotion",
                           transitioning=False, authorized=True, owns_control=True, healthy=True,
                           estop=False, manual_override=False)
        return replace(state, **{k:v for k,v in self.override.items() if k not in ("silence","selected")})

    def motion(self, **kw):
        return P30W(self.buffer, state=self.read, limits=CAP, **kw)
