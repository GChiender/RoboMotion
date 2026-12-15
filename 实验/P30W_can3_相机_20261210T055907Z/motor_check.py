from pathlib import Path
import statistics as st, collections as co, itertools as it, json, math, sys, gzip, re
root=Path(sys.argv[1])
cfg=(root/'config-snapshot.txt').read_text()
config={n:(bus,int(k)) for n,bus,k in re.findall(r'- name: "(\w+_joint)"\s+protocol_supplier: "[^"]+"\s+can_channel: "(can\d)"\s+id: \d+\s+can_id: (\d+)',cfg)}
order=sorted(config,key=config.get)
group={'front':range(8),'rear':range(8,16),'FL':[0,1,2,6],'FR':[3,4,5,7],'RL':[8,9,10,14],'RR':[11,12,13,15],'front legs':range(6),'rear legs':range(8,14),'front wheels':[6,7],'rear wheels':[14,15]}
assert len(order)==16
print(order)
def run(v):
 return max([sum(1 for _ in a) for k,a in it.groupby(v) if k] or [0])
def inspect(data):
 N=len(data)
 if not N:return
 diffs=[tuple(i==j for i,j in zip(a,b)) for a,b in zip(data,data[1:]) if b is not None and a is not None]
 print("per joint (identical count, rate %, max consecutive identical frames, max |velocity|, max |effort|, pos range, distinct values)")
 for i,k in enumerate(order):
  z=[row[i] for row in data if row is not None];m=[row[i] for row in diffs]
  print(k,config[k],sum(m),round(100*st.mean(m),2),run(m)+1,*[round(max(abs(r[x]) for r in z),5) for x in (1,2)],round(max(r[0] for r in z)-min(r[0] for r in z),6),len(set(z)))
 for g,idx in group.items():
  z=[sum(d[i] for i in idx) for d in diffs]
  pr=math.prod(st.mean(r[i] for r in diffs) for i in idx)
  print(g,sorted(co.Counter(z).items()),'all repeated run',run([x==len(idx) for x in z]),'nominal if independent',round(len(z)*pr,4))
 print("simultaneous 8/8 across both buses",sum(all(d) for d in diffs))
 print("rear co-repeat count")
 for i in range(8,16):print(i,[sum(r[i] and r[j] for r in diffs) for j in range(8,16)])
 print("rear 4+ same top patterns",co.Counter(tuple(j+1 for j in range(8) if r[j+8]) for r in diffs if sum(r[8:])>=4).most_common(16))
 print("front 4+ same top patterns",co.Counter(tuple(j+1 for j in range(8) if r[j]) for r in diffs if sum(r[:8])>=4).most_common(16))
allrows=[]
for d in (root,root/'repeat'):
 rows=[]; cmd=set(); n=0; ts=[]; heart=[]
 with gzip.open(d/'decoded.jsonl.gz') as f:
  for line in f:
   if b'"latentos/joint_' not in line:continue
   a,m,t,x=json.loads(line)
   if t not in ('latentos/joint_state','latentos/joint_command_mit'):continue
   assert len(x['joint_name'])==16 and set(x['joint_name'])==set(order)
   ids=[x['joint_name'].index(k) for k in order]
   if t=='latentos/joint_command_mit':
    n+=1;cmd.add(tuple(tuple(x[k][i] for k in ('position','velocity','effort','stiffness','damping','max_effort')) for i in ids))
    assert len(set(x['heart']))==1;heart.append(x['heart'][0]);continue
   assert set(x['err_num'])=={0} and set(x['state_num'])=={4096} and set(x['heart'])=={0}
   rows.append([tuple(x[k][i] for k in ('position','velocity','effort','motor_temp','pcb_temp','state_num','err_num','heart')) for i in ids]);ts.append(x['send_time_ns'])
 print(d,len(rows),n,max(b-a for a,b in zip(ts,ts[1:])),len(cmd),set(next(iter(cmd))),co.Counter(b-a for a,b in zip(heart,heart[1:])).most_common())
 inspect(rows);allrows.extend(rows+[None])
print("both")
inspect(allrows)
print("controller stat")
for file in ('hardware.txt','can-samples.txt','final-board.txt'):
 for l in (root/file).read_text().splitlines():
  if not l.startswith('[{"ifindex"'):continue
  for v in json.loads(l):
   if v['ifname'] not in ('can2','can3'):continue
   print(file,v['ifname'],v['linkinfo']['info_xstats'],v['stats64']['rx']['packets'],v['stats64']['tx']['packets'],v['stats64']['rx']['over_errors'],v['stats64']['tx']['dropped'])
same=[tuple(i==j for i,j in zip(a,b)) for a,b in zip(allrows,allrows[1:]) if a is not None and b is not None]
front=[i for i,v in enumerate(same) if all(v[:6])]
rear=[i for i,v in enumerate(same) if all(v[8:14])]
print("front, rear, both, any difference",len(front),len(rear),len(set(front)&set(rear)),sorted(set(front)^set(rear)))
print(front)
print(rear)
print('rear with clear front',sum(all(v[8:14]) and not all(v[:6]) for v in same))
print('front+rear 12 group run',run([all(v[:6]) and all(v[8:14]) for v in same]))
print('repeat transitions apart from all 12 legs repeated',sum(1 for v in same if not (all(v[:6]) and all(v[8:14]))))
print('combination codes independent of leg repeat',co.Counter(tuple(i for i,z in enumerate(v[8:],1) if z) for v in same if not all(v[8:14])).most_common(25))
samples=[json.loads(l) for l in (root/'can-samples.txt').read_text().splitlines() if l.startswith('[{"ifindex"')]
for r,s in list(zip(samples,samples[1:])) + [(samples[0],samples[-1])]:
 vls=[]
 for a,b in zip(r,s):
  row=[b['stats64'][d][f]-a['stats64'][d][f] for d in ('rx','tx') for f in ('packets','bytes')]+[b['linkinfo']['info_xstats'][f]-a['linkinfo']['info_xstats'][f] for f in ('error_warning','error_passive')]
  vls.append(row)
 print(vls[:2], 'diff', [x-y for x,y in zip(vls[1],vls[0])])
starts=[]
for d in (root,root/'repeat'):
 stamps=[]; rows=[]
 with gzip.open(d/'decoded.jsonl.gz') as f:
  for line in f:
   if b'"latentos/joint_state"' not in line: continue
   t,m,k,x=json.loads(line)
   ids=[x['joint_name'].index(n) for n in order if 'foot' not in n]
   rows.append(tuple(tuple(x[k][i] for k in ('position','velocity','effort','motor_temp','pcb_temp','state_num','err_num','heart')) for i in ids)); stamps.append(x['send_time_ns'])
 runs=[(sig,len(list(v))) for sig,v in it.groupby(a==b for a,b in zip(rows,rows[1:]))]
 ind=0;ts0=[];span=[];groups=[]
 for sig,n in runs:
  if sig:ts0.append(stamps[ind]);span.append((stamps[ind+n]-stamps[ind])/1e6);groups.append(n)
  ind+=n
 print(d,'n',len(ts0),'runs',set(groups),'span ms',min(span),max(span),'period ms',min((b-a)/1e6 for a,b in zip(ts0,ts0[1:])),max((b-a)/1e6 for a,b in zip(ts0,ts0[1:])))
 starts.extend(ts0)
print('gap end-to-begin across segments', (starts[20]-starts[19])/1e6,'ms; cycles=',(starts[20]-starts[19])/512e6)
