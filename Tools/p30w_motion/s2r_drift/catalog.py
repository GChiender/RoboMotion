"""Offline evidence for the slip check, with source names and hashes for each table."""
from pathlib import Path
from contextlib import closing
import sqlite3
import sys
from s2r_settle.catalog import sha, put, table, relative, check, require

MOTION = Path('视觉/独立滑移01')
TREES = [MOTION, MOTION.with_name('平移观测01'), MOTION.with_name('航向余量01'), Path('原厂策略闭环/驱动复核01')]
PREFIX = ['motion', 'optic', 'yaw', 'torque']
KEYS = {'任务':'runs', '回执':'acks', '恢复':'resumes', '长停/复核':'park', '实际':'observed',
        '代理拆解':'proxy', '分组':'groups', '分轮':'wheel', '分载':'load', '分载区间':'bands',
        '力矩尺度':'scale', '方向':'direction', '首拍':'first', '开发/开发指标':'dev_scores',
        '余量':'margin', '再超限':'recross', '切换':'holds', '到位':'acks', '点检':'panels',
        '选参':'choice', '逐拍修正':'commands', '配对':'pairs', '坐下汇总':'sit',
        '整圈角差':'rotation', '坐下逐对':'pairs', '坐下背景':'background', '事后分位检验':'sensitivity'}
for split in ['D1','D2']:
    for k,v in [('像素探针','probe'),('分位','quantile'),('判定','decision'),('双侧','sides'),
                ('帧','frames'),('探针汇总','summary'),('窗口','windows')]:
        KEYS[split+k]=split.lower()+'_'+v
for split,prefix in [('开发','dev'),('复验','review')]:
    for k,v in [('同轴','axis'),('回读搜索','search'),('轨迹','trace')]:
        KEYS[split+'/'+k]=prefix+'_'+v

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
                rel=prefix+'_'+KEYS[tag]
                n,mapping=table(cx,f,rel)
                sources.append(dict(path=name,table_name=rel,rows=n,sha256=digest))
                fields.extend(dict(table_name=rel,column_name=c,original=o) for c,o in mapping.items())
        for name,data in [('artifacts',files),('sources',sources),('fields',fields)]:put(cx,name,data)
        primary='site,surface,model,part,variant,scenario'
        for name,cols,count in [('motion_runs',primary,294),('motion_acks',primary+',"index"',1652),
                                ('motion_resumes',primary,142), ('motion_park','surface,model,mode,branch',174),
                                ('artifacts','path',4663), ('sources','table_name',48)]:
            cx.execute(f'create unique index ix_{name} on {name}({cols})')
            require(cx.execute(f'select count(*) from {name}').fetchone()==(count,),name)
        cx.execute("""create view slip as select *, (lag_ms is not null and lag_ms<first80_ms) as timely
                      from motion_runs where peak_mm is not null""")
        cx.execute("""create view outcome as select part,scenario,variant,count(*) as n,sum(completed) as done,
                   count(restart_mm) as released, max(peak_mm) as max_slide_mm,max(alarm_mm) as max_at_alarm_mm
                   from motion_runs group by part,scenario,variant""")
        cx.execute("""create view last_pass as select * from motion_runs where part='持续检查'""")
        require(cx.execute('select count(*),sum(completed),sum(invalid_restarts),sum(invalid_steps),sum(over_steps) from last_pass')
                .fetchone()==(66,32,0,0,0),'nominal')
        require(cx.execute("""select count(*),sum(timely),count(restart) from slip where part='持续检查'""")
                .fetchone()==(34,34,0),'alarm coverage')
        require(cx.execute('select count(*) from yaw_runs').fetchone()==(152,),'yaw')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',),'database')
    print(dict(tables=len(sources)+3,views=3,files=len(files),csv_rows=sum(r['rows'] for r in sources),sha256=sha(db)))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
