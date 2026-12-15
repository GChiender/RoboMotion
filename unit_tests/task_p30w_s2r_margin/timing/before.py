"""Angular evidence only. No output authorizes motion."""
M=1_000_000
class Gate:
    def __init__(self):self.last=None
    def sample(self,now,stamp,w):
        self.last=now
    def status(self,now):
        return 'quiet' if self.last else 'missing'
