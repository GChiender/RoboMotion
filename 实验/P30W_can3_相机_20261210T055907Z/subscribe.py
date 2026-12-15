import gzip,json,time,sys,zenoh,collections,os
from pathlib import Path
from datetime import datetime,timezone
endpoint=sys.argv[1]
path=Path(sys.argv[2])
seconds=float(sys.argv[3])
cfg=zenoh.Config.from_json5(json.dumps({'mode':'client','connect':{'endpoints':['tcp/'+endpoint],'timeout_ms':4000,'exit_on_failure':True},'scouting':{'multicast':{'enabled':False},'gossip':{'enabled':False}},'transport':{'shared_memory':{'enabled':False}}}))
rows=[]; counts=collections.Counter(); sizes=collections.Counter(); skipped=collections.Counter()
def rx(s):
 t=time.time_ns(); m=time.monotonic_ns(); name=str(s.key_expr); n=len(s.payload)
 counts[name]+=1;sizes[name]+=n
 if any(token in name.lower() for token in ('password','credential','token','private_key','/auth/','/login')) or n>512*1024 or sizes[name]>40*1024*1024:
  skipped[name]+=1;return
 rows.append((t,m,name,bytes(s.payload)))
print('subscribe',endpoint,flush=True)
with zenoh.open(cfg) as ses:
 sub=ses.declare_subscriber('latentos/**',rx)
 start=time.time_ns()
 time.sleep(seconds)
 sub.undeclare()
 stop=time.time_ns()
print('received',len(rows),counts,flush=True)
meta={'endpoint':endpoint,'start_ns':start,'end_ns':stop,'frames':counts,'bytes':sizes,'omitted':skipped,'order':['host_unix_ns','host_mono_ns','key','payload_hex']}
(path/'channels.json').write_text(json.dumps(meta,indent=2))
with gzip.open(path/'telemetry.jsonl.gz','wt',compresslevel=2) as out:
 for t,m,n,p in rows:out.write(json.dumps([t,m,n,p.hex()],separators=(',',':'))+'\n')
