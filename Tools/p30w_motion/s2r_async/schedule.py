"""Dual capture and inference timestamps on an integer nanosecond simulation clock."""
from functools import lru_cache
import heapq,json
from s2r_dispatch.audit import require,sha
from .lease import MS,Fresh

MANIFEST='c56a18a4375a4536ec706878b3b53aaea71c5f1bb5d011b41b529f85bc08dbd6'
PROFILES={'native':(None,None),'cap20':(20,100),'cap30':(30,100),'cap40':(40,100),
          'cap60':(60,100),'goal':(30,80)}


def simulate_ready(received,previous,old_rx,old_ready,pc):
    """Preserve observed residence duration, pessimistically charging prior queue time again.
    With pc=None the result is the supplied original clock (previous is the native timestamp).
    """
    if pc is None:return previous
    return max(received,previous)+((old_ready-old_rx)*pc+99)//100


@lru_cache(maxsize=1)
def original(path):
    manifest=path/'SHA256SUMS'
    require(sha(manifest)==MANIFEST,'input version')
    for line in manifest.read_text().splitlines():
        require(sha(path/line[66:])==line[:64],'input sha')
    rows=[json.loads(s) for s in (path/'full.jsonl').read_text().splitlines()]
    require(len(rows)==5301 and all(r['seq']==i and r['age_ns']==r['ready_ns']-r['stamp_ns']
        and r['stamp_ns']<=r['received_ns']<=r['ready_ns'] and r['skew_ns']<=10*MS
        and [v['camera'] for v in r['views']]==['video0','video2'] for i,r in enumerate(rows)),'clock data')
    return rows


class Calendar:
    def __init__(self):
        self.gate=Fresh()
        self.queue=[]
        self.alerts=[]
        self.errors=[]

    def add(self,row,early=()):
        heapq.heappush(self.queue,(row[2],row))
        for arrival,who in early:
            heapq.heappush(self.alerts,(arrival,row[0],who))

    def sample(self,t,clear=True):
        full=[];alert=[];bad=[]
        while self.errors and self.errors[0][0]<=t:bad.append(heapq.heappop(self.errors)[1])
        while self.queue and self.queue[0][0]<=t:full.append(heapq.heappop(self.queue)[1])
        while self.alerts and self.alerts[0][0]<=t:alert.append(heapq.heappop(self.alerts)[1:])
        v=self.gate.tick(t,full,alert,bad,clear)
        return dict(v,delivered=[f[0] for f in full],alerts=[a[0] for a in alert],errors=bad)
