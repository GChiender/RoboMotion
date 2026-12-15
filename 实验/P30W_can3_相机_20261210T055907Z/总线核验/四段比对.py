import gzip,collections,datetime as dt, json
from pathlib import Path
tz=dt.timezone(dt.timedelta(hours=8))
report=[]
for p in ['can-raw.txt.gz','can-more.txt.gz','实机验收_061239/can.txt.gz','can3-recheck.log.gz']:
 frames=[]; errors=collections.Counter(); packets=collections.Counter(); drops=0
 for line in gzip.open(p,'rt'):
  r=line.split()
  if len(r)==8 and r[1]=='can3':
   ns=int(r[0]);cid=int(r[3],16);data=bytes.fromhex(r[-1]);drops=max(drops,int(r[6]))
  elif r and r[0].startswith('(') and r[1]=='can3':
   ns=int(r[0].strip('()').replace('.',''))*1000;cid=int(r[2].split('#')[0],16)
   data=bytes.fromhex(r[2].split('##')[1][1:] if '##' in r[2] else r[2].split('#')[1])
  else:continue
  if cid==0x20000004:errors[hex(data[1])]+=1
  else:packets[hex(cid)]+=1
  frames.append((ns,cid,data))
 events=[]
 for i,(ns,cid,data) in enumerate(frames):
  if cid!=0x310:continue
  pre=next(f for f in reversed(frames[:i]) if f[1]==0x408)
  post=next(f for f in frames[i+1:] if f[1]==0x408)
  left=max(j for j in range(i) if frames[j][1]==0x400);right=next(j for j in range(i+1,len(frames)) if frames[j][1]==0x400)
  counts=collections.Counter(hex(j) for t,j,x in frames[left:right])
  other=collections.Counter(hex(j) for t,j,x in frames if x==data[:12])
  assert counts['0x408']==0 and counts['0x407']==1 and len(data)==64 and not any(data[12:])
  ev={'time':dt.datetime.fromtimestamp(ns/1e9,tz).isoformat(),'timestamp_ns':ns,'previous_408':pre[0],'next_408':post[0],'gap_ms':(post[0]-pre[0])/1e6,'prior_passive_us':(ns-frames[i-1][0])/1000 if frames[i-1][1]==0x20000004 and frames[i-1][2][1]==32 else None,'payload_prefix':data[:12].hex(),'identical_12B':dict(other),'cycle':dict(counts)}
  events.append(ev)
 result={'file':p,'elapsed_s':(frames[-1][0]-frames[0][0])/1e9,'packets':packets,'notifications':errors,'max_reported_drop':drops,'unexpected_310':events}
 print(p,errors,[(e['gap_ms'],e['prior_passive_us'],e['identical_12B']) for e in events])
 report.append(result)
Path('总线核验/四段比对.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
