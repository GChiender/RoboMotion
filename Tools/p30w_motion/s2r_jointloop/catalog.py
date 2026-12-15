"""Reconstruct searchable CSV and frame/trajectory links from the four archived trees only."""
from pathlib import Path
import sqlite3,re,json,sys
from s2r_contact.catalog import relative,require,read,load,field,csv_out,sha,write
MOTION=Path('视觉/异步联调01')
PHASE=Path('原厂策略闭环/步态分解01')
CAM=MOTION.with_name('本台图像时序01')
LAND=MOTION.with_name('独立定位01')
TREES=[MOTION,PHASE,CAM,LAND]
CSV={
    MOTION:dict(zip('trial resume receipt cold'.split(),['逐次','恢复','回执','全程'])),
    PHASE:dict(zip('single_wheel pause forecast forecast_axis prefix frequency physical per_axis support energy'.split(),
          '单轮锁相 间歇 预测汇总 预测逐轴 历史起点 相位 物理 逐轴 支撑 分解'.split())),
    CAM:dict(zip('fault period handoff alternate'.split(),'faults periods handoffs D_differences'.split())),
    LAND:dict(zip('fixtures_detail maps origins drift drift_detail conditions fixtures corridor proof'.split(),
        '设施变化逐条 按图及模型 逐圈来源 注册误差 注册误差逐条 按条件 设施变化 平行走廊 逐回执'.split()))
}


def put(con,name,rows):
    def numeric(x):
        return x in ('',None) or re.fullmatch(r'[-+]?(?:[0-9]+|[0-9]*\.[0-9]+)(?:[eE][-+]?[0-9]+)?',str(x))
    cols=list(rows[0])
    require(all(list(r)==cols for r in rows),'schema')
    schema=','.join(field(c)+(' NUMERIC' if all(numeric(r[c]) for r in rows) else ' TEXT') for c in cols)
    con.execute('create table '+field(name)+' ('+schema+')')
    con.executemany('insert into '+field(name)+' values ('+','.join(['?']*len(cols))+')',
         (tuple(None if r[c]=='' else r[c] for c in cols) for r in rows))
    require(con.execute('select count(*) from '+field(name)).fetchone()[0]==len(rows),'row count')


def index(rows):
    d={(r['group'],r['name']):r for r in rows}
    require(len(d)==len(rows),'not unique')
    return d


def link(root,g,n):
    p=MOTION/relative(g)/relative(n)
    require((root/p).resolve().is_relative_to((root/MOTION).resolve()),'escape')
    return p


def traces(root,rows):
    found=index(rows)
    for g,n in found:
        p=link(root,g,n)
        origin=next(r for r in load(root/p.parent/'results.json') if r['name']==n)
        for f,k in [('trace.npz','npz'),('review.json','decision'),('input.json','extra')]:
            if k=='extra' and k not in origin:continue
            require(sha(root/p/f)==origin[k],'hash mismatch '+str(p))
        yield dict(group=g,name=n,trace=str(p/'trace.npz'),review=str(p/'review.json'),sha256=origin['npz'])


def validity(r,links):
    require(isinstance(links,bool),'missing telemetry linkage')
    return dict(strict_links=int(links),valid=int(links and not r['fault']))


def cameras(root):
    with (root/CAM/'full.jsonl').open() as f:
        for i,line in enumerate(f):
            r=json.loads(line)
            require(i==r['seq'],'non contiguous')
            row=dict(seq=i,ready_ns=r['ready_ns'],age_ns=r['age_ns'],skew_ns=r['skew_ns'],
                 first_ns=min([a[0] for a in r['early']],default=None),
                 person=int(r['people_risk']),alarm=int(r['alarm']),fault=','.join(r['invalid']))
            yield dict(**row,**validity(row,r['strict_links']))


def run(root,out,db):
    require(not db.exists() and not out.exists(),'existing target')
    sources=[]
    data={}
    for tree,names in CSV.items():
        for k,n in names.items():
            p=tree/'复核'/(n+'.csv') if tree==MOTION else next((root/tree).rglob(n+'.csv')).relative_to(root)
            data[k]=read(root/p)
            sources.append(dict(table_name=k,rows=len(data[k]),source=str(p),sha256=sha(root/p)))
    extra=dict(clearance='路径复查/逐段',visit='路径复查/三点与返程',trips='路径复查/逐圈',
               bounds='路径复查/独立下界',comparison='短窗制动/同窗',braking='短窗制动/对照',route='48图双模型',
               staged='整圈制动/成对',staged_trials='整圈制动/逐次',staged_replies='整圈制动/回执',
               staged_resume='整圈制动/恢复',staged_bounds='整圈制动/路径复查/独立下界',
               staged_legs='整圈制动/路径复查/逐段',staged_arrivals='整圈制动/路径复查/三点与返程')
    for name,item in extra.items():
        p=MOTION/(item+'.csv')
        data[name]=read(root/p)
        sources.append(dict(table_name=name,rows=len(data[name]),source=str(p),sha256=sha(root/p)))
    data['stream']=list(cameras(root))
    data['artifact']=list(traces(root,data['trial']))
    data['sources']=sources
    require(len(data['artifact'])==219 and len(data['stream'])==5301,'coverage')
    with sqlite3.connect(db) as con:
        for name,records in data.items():put(con,name,records)
        for tab in ['trial','artifact']:
            con.execute('create unique index '+tab+'_key on '+tab+' ("group",name)')
        con.execute('create unique index pair_id on stream(seq)')
        con.execute('create index axes on per_axis(source,model,joint)')
        con.execute('create index decision on receipt("group",name,ms)')
        con.execute('create view flat as select t.*,a.trace,a.review from trial t join artifact a using("group",name) '
                    "where t.mode='clean'")
        require(con.execute('select count(*),count(distinct scene) from flat').fetchone()==(96,48),'plans')
        require(con.execute('select count(*) from stream where first_ns is null').fetchone()[0]>0,'nulls')
    con.close()
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        require(con.execute('pragma integrity_check').fetchall()==[('ok',)],'sqlite')
    con.close()
    out.mkdir()
    for k in ('artifact','sources'):csv_out(out/(k+'.csv'),data[k])
    # Preserve the archived v1 CSV projection. The DB also indexes the original telemetry linkage.
    csv_out(out/'stream.csv',[{k:v for k,v in r.items() if k not in ('valid','strict_links')} for r in data['stream']])
    sizes={k:len(v) for k,v in data.items()}
    write(out/'counts.json',sizes)
    print(len(sizes),sum(sizes.values()),sha(db))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
