"""Rebuild an offline SQLite catalog and its source map from the five archived trees."""
import csv, json, re, sqlite3, sys
from pathlib import Path
from s2r_contact.catalog import relative, require, sha, load, write, csv_out
from s2r_jointloop.catalog import put

MOTION=Path('原厂策略闭环/双拍时钟01')
TREES=[MOTION,MOTION.with_name('边沿时标01'),Path('视觉/图像时移01'),Path('视觉/长停复核01'),Path('视觉/共偏复核01')]
PREFIX=['motion','edge','image','hold','margin']
KEYS={'开发/时钟':'dev_clock','复验/时钟':'review_clock','开发/误差':'dev_error',
      '复验/误差':'review_error','开发/逐轴':'dev_axis','复验/逐轴':'review_axis',
      '响应/逐轴':'response','响应/汇总':'response_summary','前史/目标':'target',
      '前史/自主':'free','前史/逐轴':'axis','起转128':'departures','主表':'summary'}

def columns(keys):
    require(keys and len(set(keys))==len(keys) and all(keys),'ambiguous header')
    names=[]
    for i,k in enumerate(keys):
        if not re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',k) or k.lower() in {n.lower() for n in names}:
            k='c%03d'%i
            while k.lower() in {n.lower() for n in names}:k+='_'
        names.append(k)
    return names

def files(p):
    require(not p.is_symlink() and p.is_dir(),'missing source')
    found=[]
    for f in sorted(p.rglob('*')):
        require(not f.is_symlink() and f.resolve().is_relative_to(p.resolve()),'alias')
        if f.is_file() and '复核索引' not in f.relative_to(p).parts and f.name!='SHA256SUMS':found.append(f)
    require(found,'empty')
    return found

def table(cx,path,name):
    with path.open(encoding='utf-8-sig',newline='') as fh:
        data=csv.reader(fh)
        original=next(data)
        names=columns(original)
        rows=[dict(zip(names,row,strict=True)) for row in data]
    require(rows,'empty table')
    put(cx,name,rows)
    return len(rows),dict(zip(names,original))

def run(root,out,db):
    require(not db.exists() and not out.exists(),'destination exists')
    sources,artifacts,fields=[],[],[]
    with sqlite3.connect(db) as cx:
        for t,prefix in zip(TREES,PREFIX,strict=True):
            for f in files(root/t):
                rel=str(f.relative_to(root))
                tag=f.relative_to(root/t).with_suffix('').as_posix()
                digest=sha(f)
                artifacts.append(dict(folder=prefix,path=rel,sha256=digest,size=f.stat().st_size))
                if f.suffix!='.csv':continue
                name=prefix+'_'+KEYS.get(tag,'data%02d'%len(sources))
                n,mapping=table(cx,f,name)
                sources.append(dict(table_name=name,path=rel,sha256=digest,rows=n))
                fields.extend(dict(table_name=name,column_name=k,original=v) for k,v in mapping.items())
        cases=load(root/MOTION/'前史/choices.json')['cases']
        put(cx,'history_choices',[dict(source=name,**r) for name,r in cases.items()])
        for name,rows in [('artifacts',artifacts),('sources',sources),('fields',fields)]:put(cx,name,rows)
        require(cx.execute('select count(*) from motion_response').fetchone()==(1536,),'response count')
        require(cx.execute('select sum(packet_hits),sum(n) from motion_target').fetchone()==(4033,4147),'targets')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',),'sqlite integrity')
    cx.close()
    out.mkdir()
    for name,rows in [('artifacts',artifacts),('sources',sources),('fields',fields)]:csv_out(out/(name+'.csv'),rows)
    counts=dict(tables=len(sources)+4,files=len(artifacts),cases=len(cases),csv_rows=sum(r['rows'] for r in sources),
                sqlite_sha256=sha(db))
    write(out/'counts.json',counts)
    print(counts)

if __name__=='__main__':run(*map(Path,sys.argv[1:]))
