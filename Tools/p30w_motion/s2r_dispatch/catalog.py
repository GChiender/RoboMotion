"""Portable database reconstructed entirely from the four local archive trees."""
from pathlib import Path
import sys
from contextlib import closing
import sqlite3
from s2r_settle.catalog import sha,put,table,relative,check,require

MOTION=Path('视觉/全身调度01')
TREES=[MOTION, MOTION.with_name('到位不确定性01'), MOTION.with_name('失联姿态01'),
        Path('原厂策略闭环/运动初速01')]
PREFIX=['mission','arrival','crouch','physical']
KEYS={'normal-a/任务':'runs','normal-a/回执':'receipts','normal-a/恢复':'resume','normal-a/灯号':'inspection',
      'fault-a/任务':'faults','fault-a/回执':'faults_acks','fault-a/恢复':'faults_resume','fault-a/灯号':'faults_lights',
      'long/复验':'extension','fine/全部':'fine','配对':'paired','tape/接入':'tape','既有路线':'prior','垂向复核':'vertical','分段':'forecast',
      '分轴':'axis','按方向':'legs','续拍复核':'later','动作逐项':'action','反例':'exceptions'}


def run(root,db):
    require(not db.exists() and not db.is_symlink(),'new database')
    sources=[];files=[];fields=[]
    with closing(sqlite3.connect(db)) as cx,cx:
        for t,prefix in zip(TREES,PREFIX,strict=True):
            folder=root/t
            found=check(folder)
            sums=folder/'SHA256SUMS'
            found[sums]=sha(sums)
            for k,(f,digest) in enumerate(sorted(found.items())):
                name=f.relative_to(root).as_posix()
                files.append(dict(folder=prefix,path=name,size=f.stat().st_size,sha256=digest))
                if f.suffix!='.csv':continue
                tag=f.relative_to(folder).with_suffix('').as_posix()
                rel=prefix+'_'+KEYS.get(tag,'data%03d'%k)
                n,mapping=table(cx,f,rel)
                sources.append(dict(path=name,table_name=rel,rows=n,sha256=digest))
                fields.extend(dict(table_name=rel,column_name=c,original=o) for c,o in mapping.items())
        for name,data in [('artifacts',files),('sources',sources),('fields',fields)]:put(cx,name,data)
        for table_name,columns in [('mission_runs','site,model,mode'),('mission_receipts','site,model,mode,"index"'),
               ('mission_faults','site,model,mode,"case"'),('mission_fine','site,model,ms'),
               ('mission_tape','site,model,mode,seq'),('artifacts','path')]:
            cx.execute('create unique index ix_'+table_name+' on '+table_name+'('+columns+')')
        require(cx.execute('select count(*),count(distinct map_sha) from mission_runs').fetchone()==(240,60),'layout')
        require(cx.execute('select count(*) from mission_faults').fetchone()==(112,),'faults')
        require(cx.execute('select count(*) from mission_tape').fetchone()==(48,),'tape')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',),'database')
    print(dict(tables=len(sources)+3,files=len(files),csv_rows=sum(r['rows'] for r in sources),sha256=sha(db)))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
