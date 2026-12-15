"""Station perception has no access to fixture labels, route state, future frames or maps."""
from hashlib import sha256
from . import panel

class Reader:
    def __init__(self,strict):
        self.strict=strict
        self.seen=set()
    def vote(self,im):
        tag=panel.classify(im) if self.strict else panel.baseline(im)
        if not self.strict or tag!="normal":return tag
        digest=sha256(im.tobytes()).digest()
        if digest in self.seen:return "unknown"
        self.seen.add(digest)
        return tag
