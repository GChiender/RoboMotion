"""Rebuild this local audit from sealed CSV and SHA-256 inventories only."""
from pathlib import Path
import sys,sqlite3
from contextlib import closing
from s2r_settle.catalog import sha,put,table,relative,check,require

MOTION=Path('视觉/动静切换01')
TREES=[MOTION,MOTION.with_name('双摄旋转01'),MOTION.with_name('静立扰动01'),Path('原厂策略闭环/轮速观测01')]
PREFIX=['motion','optic','stand','wheel']
KEYS={'全部环境':'sites','任务':'runs','恢复':'resumes','到位':'acks','切换':'holds','点检':'panels','同状态/停车':'brakes',
      '再超限':'recross','固定参考':'anchors','试次':'tests','临界补测/试次':'edge','差值':'paired','四轮':'four',
      '分组':'groups','分轴':'axes','配对':'paired','方向':'direction','逐窗':'windows','时间相位':'phase',
      '首拍下界':'lower','编码增量':'encoder','留出长段':'intervals','交付反例':'errors'}
KEYS.update({'新图/'+k:'new_'+KEYS[k] for k in ('任务','恢复','到位','切换','点检')})
for split in ['D1','D2']:
    for k,v in [('交付复验','release'),('交付分组','scores'),('视觉','views'),('累计','angle'),('补偿','compensation')]:
        KEYS[split+k]=split.lower()+'_'+v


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
        primary='site,surface,model,rule,"case"'
        for name,cols,count in [('motion_sites','site',70),('motion_runs',primary,156),('motion_new_runs',primary,72),
           ('motion_acks',primary+',step',1700),('motion_new_acks',primary+',step',1056),
           ('motion_resumes',primary,126),('motion_new_resumes',primary,72),
           ('motion_holds',primary+',at_ms',1488),('motion_new_holds',primary+',at_ms',912),
           ('motion_brakes',primary,156),('motion_recross',primary+',zero_ms',26),('motion_anchors',primary+',at_ms',1655),
           ('stand_tests','surface,model,mode',46),('stand_edge','surface,model,mode',12),
           ('wheel_lower','segment,model,axis,support_ms',720),('artifacts','path',2714)]:
            cx.execute(f'create unique index ix_{name} on {name}({cols})')
            require(cx.execute(f'select count(*) from {name}').fetchone()==(count,),name)
        cx.execute('create unique index layout_geometry on motion_sites(occupancy)')
        for short,src1,src2 in [('routes','runs','new_runs'),('arrivals','acks','new_acks'),
                                ('resumes','resumes','new_resumes'),('inspections','panels','new_panels')]:
            cx.execute(f'create view {short} as select * from motion_{src1} union all select * from motion_{src2}')
        require(cx.execute("select count(*),sum(bad),sum(over_steps),sum(returned),sum(loss_ok) from routes").fetchone()
                ==(228,0,0,189,22),'route coverage')
        require(cx.execute('select count(*),sum(accepted) from inspections').fetchone()==(585,580),'station coverage')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',),'database')
    print(dict(tables=len(sources)+3,views=4,files=len(files),csv_rows=sum(r['rows'] for r in sources),sha256=sha(db)))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
