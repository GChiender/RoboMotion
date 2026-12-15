"""Streaming LatentOS subscriber. Raw samples retained, no control publishers."""
from pathlib import Path
import collections,gzip,json,os,queue,signal,sys,time,threading
class Writer:
 def __init__(self,root,endpoint,seconds):
  self.root=Path(root);self.endpoint=endpoint;self.span=int(seconds*1e9)
  self.count=0;self.file=None;self.excluded=0
 def write(self,t,m,key,payload):
  if any(x in key.lower() for x in ('password','credential','token','private_key','/auth/','/login')):
   self.excluded+=1;return
  if self.file and (m-self.m0>=self.span or m-self.last_m>1_000_000_000): self.close()
  if not self.file:
   self.count+=1;self.p=self.root/('%06d'%self.count);self.p.mkdir()
   self.m0=m;self.start=t;self.frames=collections.Counter();self.sizes=collections.Counter()
   self.file=gzip.open(self.p/'telemetry.partial','xb',compresslevel=1)
  self.file.write((json.dumps((t,m,key,payload.hex()),separators=(',',':'))+'\n').encode())
  self.frames[key]+=1;self.sizes[key]+=len(payload);self.last=t;self.last_m=m
 def close(self):
  if not self.file:return
  self.file.close();self.file=None
  (self.p/'telemetry.partial').rename(self.p/'telemetry.jsonl.gz')
  data=dict(endpoint=self.endpoint,start_ns=self.start,end_ns=self.last,first_mono_ns=self.m0,last_mono_ns=self.last_m,frames=self.frames,bytes=self.sizes,omitted={},order=['host_unix_ns','host_mono_ns','key','payload_hex'])
  (self.p/'channels.json').write_text(json.dumps(data,indent=2))
  print(self.p.name,sum(self.frames.values()),len(self.frames),self.start,self.last,flush=True)

def main():
 import zenoh
 ep,folder,duration,span=sys.argv[1:];root=Path(folder);root.mkdir()
 stop=threading.Event()
 for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,lambda *_:stop.set())
 duration=float(duration);end=time.monotonic()+duration if duration else float('inf')
 w=Writer(root,ep,int(span));q=queue.Queue(maxsize=16384);stats=collections.Counter()
 def rx(s):
  msg=(time.time_ns(),time.monotonic_ns(),str(s.key_expr),bytes(s.payload))
  try:q.put_nowait(msg)
  except queue.Full:stats['queue_overflow']+=1
 def drain():
  try:
   while True:
    v=q.get()
    if v is None:break
    w.write(*v)
   w.close()
  except Exception as ex:
   stats['storage_failure']+=1;print(repr(ex),file=sys.stderr,flush=True);stop.set()
 thread=threading.Thread(target=drain);thread.start()
 try:
  while not stop.is_set() and time.monotonic()<end:
   try:
    cfg=zenoh.Config.from_json5(json.dumps({'mode':'client','connect':{'endpoints':['tcp/'+ep],'timeout_ms':3000,'exit_on_failure':True},'scouting':{'multicast':{'enabled':False},'gossip':{'enabled':False}},'transport':{'shared_memory':{'enabled':False}}}))
    with zenoh.open(cfg) as sess:
     sub=sess.declare_subscriber('latentos/**',rx)
     try:
      while time.monotonic()<end and not stop.wait(.1):
       if sess.is_closed():break
     finally:
      if not sess.is_closed():sub.undeclare()
   except Exception as ex:
    stats['open_or_transport_errors']+=1;print(time.time_ns(),str(ex)[:250],file=sys.stderr,flush=True);stop.wait(1)
 finally:
  while thread.is_alive():
   try:q.put(None,timeout=.2);break
   except queue.Full:pass
  thread.join()
  stats.update({'segments':w.count,'excluded_auth':w.excluded})
  (root/'summary.json').write_text(json.dumps(stats,indent=2))
 if not w.count or stats['queue_overflow'] or stats['storage_failure']:sys.exit(2)
if __name__=='__main__':main()
