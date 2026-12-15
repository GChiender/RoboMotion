"""Extend the last ten-tree verified catalog with geometry, contact and dual-camera tests."""
import sys,sqlite3
from contextlib import closing
from pathlib import Path
from s2r_margin import catalog as prev
from s2r_settle.catalog import sha,require,table,relative,check

TREES=[Path('视觉/巡检新图01'),Path('原厂策略闭环/制动力矩01'),Path('视觉/过渡恢复01'),*prev.TREES]
SIZES=[4027,18,13,*prev.SIZES]
KEYS={'复核/统计':'scores','复核/对照':'pairs','复核/前缀':'prefix','到位':'arrival','静态复核':'plans','逐段':'segments',
    '摩擦核验/滑移':'slips','摩擦核验/统计':'sensitivity','摩擦核验/过程':'curves','分段':'means','事件':'events',
    '轮地冲量':'impact','逐轴':'axis','换向':'reversals','故障目标':'timing','逐故障':'faults'}
for a,b in [('新图','new'),('历史','prior')]:
    for tag,alias in [('任务','missions'),('点检','photos'),('时序','times'),('恢复','resets'),('停车','holds'),('回执','receipts')]:
        KEYS[a+'核验/'+tag]=b+'_'+alias

def run(o,db):
    prev.run(o,db)
    with closing(sqlite3.connect(db)) as cx,cx:
        i=0
        for prefix,path,size in zip(['fresh','yaw','eye'],TREES[:3],SIZES[:3],strict=True):
            root=o/path;manifest=check(root)
            manifest[root/'SHA256SUMS']=sha(root/'SHA256SUMS')
            require(len(manifest)==size,'missing files')
            for f,digest in sorted(manifest.items()):
                src=f.relative_to(o).as_posix()
                cx.execute('insert into files(path,groupset,bytes,sha256) values(?,?,?,?)',(src,prefix,f.stat().st_size,digest))
                if f.suffix!='.csv':continue
                key=f.relative_to(root).with_suffix('').as_posix()
                name=prefix+'_'+KEYS.get(key,'tab%03d'%i)
                n,meta=table(cx,f,name)
                cx.execute('insert into sources(path,table_name,rows,sha256) values(?,?,?,?)',(src,name,n,digest))
                cx.executemany('insert into fields(table_name,field,origin) values(?,?,?)',[(name,k,v) for k,v in meta.items()])
                i+=1
        for name,keys in [('fresh_pairs','site,model,method'),('fresh_scores','part,model,method'),
             ('fresh_slips','site,method,scenario'),('fresh_arrival','site,model,method,read_ms'),
             ('fresh_new_missions','site,model,method'),('yaw_axis','event,mode,axis'),('eye_timing','batch,anchor,method')]:
            cx.execute(f'create unique index idx_{name} on {name} ({keys})')
        views={
         'fresh_routes':"""select a.*,f.bytes from fresh_pairs a join files f on f.sha256=a.trace
            and f.path=case a.historical when 1 then a.source else '视觉/巡检新图01/'||a.source end""",
         'layout_review':"""select p.family,r.* from fresh_routes r join fresh_plans p using(site) where r.strict=0""",
         'new_cases':"""select part,site,model,method,strict,steps,signed,reason from fresh_new_missions union all
              select part,site,model,method,strict,steps,signed,reason from fresh_prior_missions""",
         'angle_limit':"""select * from fresh_arrival where allowed=0""",
         'friction':"""select * from fresh_sensitivity where scenario like 'mu%'""",
         'recovery':"""select * from eye_timing where anchor=0""",
         'motion_fit':"""select * from yaw_means where mode in ('none','full')"""}
        for name,query in views.items():cx.execute(f'create view {name} as '+query)
        for query,expected in [('select count(*) from files',sum(SIZES)),('select count(*) from fresh_routes',272),
            ('select count(*) from new_cases',252),('select count(*) from layout_review',18),
            ('select count(*) from angle_limit',28),('select count(*) from friction',14),
            ('select count(*) from fresh_new_receipts',3608),('select count(*) from yaw_axis',988),
            ('select sum(strict) from fresh_new_missions',174),('select count(*) from fresh_new_photos',548),
            ('select count(distinct travel_sha) from fresh_slips',144),('select count(*) from motion_fit',4),
            ("select found from recovery where batch='D2' and method='watch'",227)]:
            require(cx.execute(query).fetchone()==(expected,),query)
        data={k:cx.execute("select count(*) from sqlite_schema where type=?",(k,)).fetchone()[0] for k in ['table','view']}
        data.update(records=cx.execute('select sum(rows) from sources').fetchone()[0],files=sum(SIZES),new_tables=i)
        require(cx.execute('pragma integrity_check').fetchall()==[('ok',)],'database')
    print('frontier',data,sha(db))
if __name__=='__main__':run(*map(Path,sys.argv[1:]))
