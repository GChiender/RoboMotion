"""One-shot CPU completion fence for a single image pair, never shared between pairs."""
from threading import Event,Lock

class HostReady:
    def __init__(self):
        self.done=Event()
        self.lock=Lock()
        self.ok=False
    def _settle(self,ok):
        with self.lock:
            if self.done.is_set():
                raise RuntimeError('duplicate graph decision')
            self.ok=ok
            self.done.set()
    def publish(self):self._settle(True)
    def reject(self):self._settle(False)
    def wait(self,timeout=5):
        if not self.done.wait(timeout):raise TimeoutError('primary copy unavailable')
        if not self.ok:raise RuntimeError('primary branch failed')
        return True
