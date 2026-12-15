import os, csv, json, collections, itertools
from pathlib import Path
from operator import itemgetter
old=Path(os.environ['old'])
members=collections.defaultdict(list)
with (old/'文件索引.txt').open() as f:
 for a,sz,m in list(csv.reader(f,delimiter='\t'))[1:]:
  if a!='p.tar.zst': members[a].append((int(sz),m))
rows=[]
for a,items in members.items():
 valid=[m for sz,m in items if sz]
 with (Path('partial')/(a.split('.')[0]+'.tsv')).open() as f:
  for j,(_,it) in enumerate(itertools.groupby(csv.reader(f,delimiter='\t'),key=itemgetter(0))):
   r=list(it)
   assert int(r[0][0])==j and all(int(x[1])==i*50 for i,x in enumerate(r))
   row=[a,valid[j],r[0][2],r[-1][3],*[sum(int(x[i]) for x in r) for i in range(4,11)],*[max(float(x[i]) for x in r) for i in (11,12)],r[-1][17],r[-1][18],sum(int(x[16]) for x in r)]
   rows.append(row)
  assert j+1==len(valid)
rows.sort(key=lambda r:int(r[2]))
with open('筛查索引.tsv','w') as f:
 w=csv.writer(f,delimiter='\t')
 w.writerow('archive member send_start_ns send_end_ns n error_frames non4096_frames leg_fast wheel_fast leg_multi wheel_multi leg_peak wheel_peak leg_max_range wheel_max_range bad_internal_dt'.split())
 w.writerows(rows)
motion=[r for r in rows if r[9] or r[10]]
assert len(motion)==2 and len(rows)==1519
other=[r for r in rows if r not in motion]
result=dict(joint_archives=len(members),empty=[m for v in members.values() for sz,m in v if not sz],nonempty=len(rows),frames=sum(r[4] for r in rows),error_frames=sum(r[5] for r in rows),non4096_frames=sum(r[6] for r in rows),leg_gt_005=sum(r[7] for r in rows),wheel_gt_01=sum(r[8] for r in rows),leg_multi=sum(r[9] for r in rows),wheel_multi=sum(r[10] for r in rows),breaks=sum(r[-1] for r in rows)+sum(not 0<int(b[2])-int(a[3])<=4000000 for a,b in zip(rows,rows[1:])),motion_members=[r[1] for r in motion],single_joint_members=[r[1] for r in other if r[7] or r[8]],others_max_leg_range=max(float(r[13]) for r in other),others_max_wheel_range=max(float(r[14]) for r in other))
assert result['frames']==10175946 and result['error_frames']==57905 and result['breaks']==140
Path('筛查统计.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
print(result)
