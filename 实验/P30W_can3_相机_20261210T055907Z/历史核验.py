import json, pathlib,collections,tarfile,subprocess,hashlib,datetime as dt
base=pathlib.Path('历史记录')
meta={};total=0; combined=collections.Counter()
for p in sorted(base.glob('*.tar.zst')):
 name=p.name.split('.')[0]
 with subprocess.Popen(['zstd','-qdc',str(p)],stdout=subprocess.PIPE) as z:
  with tarfile.open(fileobj=z.stdout,mode='r|') as tar:
   for m in tar:
    assert m.isfile() and m.name.startswith(('joint/','pmu/')) and m.name not in meta
    meta[m.name]=(p.name,m.size)
  z.stdout.read(); assert z.wait()==0
 assert [n for n,(archive,_) in meta.items() if archive==p.name]==(base/(name+'.files')).read_text().splitlines()
 combined[p.name]=len([1 for _,(archive,_) in meta.items() if archive==p.name])
for index in ['recorder-index.txt','recorder-cutoff.txt']:
 req={v[2]:int(v[1]) for v in (l.split() for l in open(index))}
 print(index,'missing',sorted(set(req)-set(meta)),'shorter',[(n,req[n]-meta[n][1]) for n in sorted(set(req)&set(meta)) if meta[n][1]<req[n]])
 if index=='recorder-cutoff.txt':assert not set(req)-set(meta)
a=[json.loads(p.read_text()) for p in (base/'audit').glob('*.json')]
r={k:sum(x[k] for x in a) for k in ('records','headers','err_frames','malformed','nonincreasing','intervals_gt_4ms')}
r.update(dict(distinct_files=len(meta),joint_logs=sum(n.startswith('joint/') for n in meta),pmu_logs=sum(n.startswith('pmu/') for n in meta),archive_count=len(combined),bytes=sum(x[1] for x in meta.values()),empty_files=[n for n,(_,s) in meta.items() if s==0],joint_fault_frame_counts=sum((collections.Counter(x['errors']) for x in a),collections.Counter()),first=dt.datetime.fromtimestamp(min(x['start'] for x in a)/1e9,dt.timezone(dt.timedelta(hours=8))).isoformat(),last=dt.datetime.fromtimestamp(max(x['end'] for x in a)/1e9,dt.timezone(dt.timedelta(hours=8))).isoformat()))
print(r)
(base/'汇总.json').write_text(json.dumps(r,ensure_ascii=False,indent=2)+'\n')
(base/'文件索引.txt').write_text('archive\tbytes\tmember\n'+''.join(f'{p}\t{size}\t{n}\n' for n,(p,size) in sorted(meta.items())))
