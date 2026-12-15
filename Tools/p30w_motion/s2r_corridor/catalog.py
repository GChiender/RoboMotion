"""Read only the four sealed directories, verify their files and reproduce a new local index."""
from pathlib import Path
from contextlib import closing
import sqlite3,sys
from s2r_settle.catalog import sha,put,table,relative,check,require

MOTION=Path('视觉/视场巡检01')
TREES=[MOTION,MOTION.with_name('时变偏差01'),MOTION.with_name('航向再超限01'),Path('原厂策略闭环/接触载荷01')]
PREFIX=['motion','bias','yaw','contact']
KEYS={'任务':'runs','到位':'acks','恢复':'resumes','点检':'panels','余量':'margin','分解':'parts',
      '切换':'epochs','同窗':'equal','对照':'pairs','腿轴':'legs','逐拍':'ticks',
      '成像对照':'images','途中横穿/复核':'later','轮速积分/误差':'err','轮速积分/逐窗':'windows',
      '压力汇总':'stress','回放':'replay','固定方向':'fixed','按条件':'conditions','方向界限':'bounds',
      '轨迹':'tracks','静止':'idle','静止复算':'replicas','分向逐轮':'wheel','同刻载荷':'loads',
      '支持变化':'transition','时标敏感度':'sensitivity','轮对滑移':'slip','近地逐项':'near','配对区间':'intervals'}
for prefix,group in [('路线审核/',''),('增量审核/','relative_')]:
    for k,v in [('任务','runs'),('回执','acks'),('恢复','resumes'),('点检','panels'),('配对','pairs'),('滑移','slip')]:
        KEYS[prefix+k]=group+v
for variant,pre in [('',''),('角度拆分/','alt_')]:
    for split,tag in [('开发/','dev_'),('复验/','check_')]:
        for k,v in [('指标','scores'),('轨迹','traces')]:
            KEYS[variant+split+k]=pre+tag+v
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
        main='site,model,deg'
        for name,cols,count in [('motion_runs',main,148),('motion_acks',main+',"index"',2810),
                ('motion_panels',main+',station',407),('motion_resumes',main,140),
                ('motion_pairs','site,model',74),('motion_images','site,source_deg,angle_deg,seed',528),
                ('motion_later','site,method,scenario',16),('motion_relative_runs',main,10),
                ('motion_relative_slip','site,scenario',8),('artifacts','path',3093),
                ('sources','table_name',48),('bias_fixed','id,stream,shift_s,angle,direction',None)]:
            cx.execute(f'create unique index ix_{name} on {name}({cols})')
            if count:require(cx.execute(f'select count(*) from {name}').fetchone()==(count,),name)
        cx.execute('create view sites as select * from motion_pairs where model="sr9"')
        cx.execute('create view unsigned as select * from motion_panels where signed=0')
        cx.execute('create view differences as select * from motion_pairs where delta!=0')
        cx.execute("""create view outcomes as select deg,model,reason,count(*) n,sum(strict) ok,
                     sum(steps) acks,sum(resumes) resumed,sum(signed) verified from motion_runs
                     group by deg,model,reason""")
        require(cx.execute('select count(*),sum(straight_ok),sum(diagonal_ok) from sites').fetchone()==(70,58,63),'runs')
        require(cx.execute('select count(*) from unsigned').fetchone()==(6,),'unsigned evidence')
        require(cx.execute('select sum(strict) from motion_resumes').fetchone()==(140,),'resumes')
        require(cx.execute('select sum(strict) from motion_acks').fetchone()==(2810,),'receipts')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',),'database')
    print(dict(tables=len(sources)+3,views=4,files=len(files),csv_rows=sum(r['rows'] for r in sources),sha256=sha(db)))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
