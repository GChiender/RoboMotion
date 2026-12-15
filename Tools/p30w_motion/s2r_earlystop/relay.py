"""Only the offline graph may grant progress. Forwarding a risk can only remove clearance."""
from contextlib import nullcontext
from unittest.mock import patch
from s2r_reentry import run

def inhibit(camera,phase):
    return nullcontext() if phase in ('free','held') else patch.object(camera,'clear',False)

class Relay(run.Bus):
    def adapter(self):
        guard=self.guard
        class Early(super().adapter()):
            def tick(self,t,stopped,**kw):
                phase=guard.phase
                camera=self.run.camera
                before=bool(camera.clear)
                with inhibit(camera,phase):
                    r=super().tick(t,stopped,**kw)
                    r.update(clear_input=before,clear_delegated=bool(camera.clear),early_phase=phase)
                return r
        return Early
