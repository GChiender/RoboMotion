"""Replay only two archived timestamps. The simulated dynamics never read the telemetry."""
from pathlib import Path
from unittest.mock import patch
from contextlib import contextmanager
import sys,csv
from s2r_unified import run,long
from .deadline import Receiver,polled,TICK

HERE=run.HOME.parents[1]/'task_p30w_s2r_gapstudy/main'
PROFILES={'imuGap':('事件','imu'),'mitGap':('事件','target'),'rxGap':('收包间隔','imu')}
JOBS=[(s,k) for k in PROFILES for s in run.SITES]
PARENT='762e21bc4fce9ea47903e4c2538cfdbebb57a18df929cb7e365371963985c61a'
PINS={'事件':'cc57931484f8bbec934c303cfde858aea6eec7a27d4cc67c85b77c13cb04d2db',
      '收包间隔':'907e4ca2045933dbf6c8a35d2ce3cd5d74061af713d554fcd28e8a1948c540d2',
      '各段':'0cead0ea53a96724d8b0f155ed012e2cf9d000523e9f778ad77b7cc34876fc8b'}

def original(kind):
    source=run.HOME.parent/'periodic/正式'/(kind+'.csv')
    run.require(run.sha(source)==PINS[kind],'source changed')
    with source.open(encoding='utf-8-sig') as f:yield from csv.DictReader(f)

def intervention(site,profile):
    source,channel=PROFILES[profile]
    r=next(v for v in original(source) if v['span']=='D1' and v['channel']==channel and v['order']=='1')
    phase=run.SITES.index(site)*625_000
    first=8_000_000_000+phase
    after=first+int(r['host_gap'])
    return dict(span='D1',channel=channel,ordinal=int(r['ordinal']),phase_ns=phase,
        first=first,last=after,before=int(r['previous_board']),board=int(r['board']),
        board_gap=int(r['board_gap']),host_gap=int(r['host_gap']),poll=int(polled(first,after)))

def registration():
    src=Path(__file__)
    return dict(previous=PARENT,receiver=run.sha(src.with_name('deadline.py')),gap_trial=run.sha(src),
                gap_plan=run.sha(HERE/'plan.md'))

clean=run.design
@contextmanager
def context(site,profile):
    run.require((site,profile) in JOBS and run.sha(run.HOME.parent/'SHA256SUMS')==PARENT,'unknown trial')
    info=intervention(site,profile)
    with long.scope():
        header=run.registration
        def pins():return dict(**header(),**registration(),event=info)
        # Only a delivered packet or an elapsed deadline can raise a fault.
        observe=run.Safety.observe
        def watch(self,t,*args):
            if t>=0 and not self.fault:
                if not hasattr(self,'gap'):
                    self.gap=Receiver()
                    self.packets=[(info['first'],info['before']),(info['last'],info['board'])]
                while self.packets and self.packets[0][0]<=t*1_000_000:
                    host,board=self.packets.pop(0)
                    self.gap.accept(info['channel'],board,host)
                fault=self.gap.check(t*1_000_000)
                if fault:self.trip('_'.join(fault[:2]))
            return observe(self,t,*args)
        with patch.multiple(run,JOBS=JOBS,registration=pins,design=lambda s,k:clean(s,'clean')),patch.object(run.Safety,'observe',watch):
            yield

if __name__=='__main__':
    root,s,k=sys.argv[1:]
    with context(s,k):run.execute(Path(root),s,k)
