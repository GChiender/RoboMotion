"""Offline replay only. Begin with the frozen two-camera consumer."""
from s2r_rgb.feed import Buffer,MS


def legacy(r):
    return dict(r,seq=dict.fromkeys(('video0','video2'),r['seq']),boot=0,window=0,
                sync_ns=0,pair=True,ref=True,gap_ms=0,near=int(r['people_risk']),
                uncertain=0,obstacle=r['alarm'],retained=False)


class Gate:
    def __init__(self,rows,method):
        self.old=Buffer(list(map(legacy,rows)))

    def tick(self,now):
        return dict(admit=self.old.consume((now-self.old.base)//MS)['reason']=='no_alarm')
