"""Standalone searchable catalog. Reject incomplete manifests, duplicate cases and frame loss."""
from pathlib import Path
import sys,sqlite3
from contextlib import closing
from s2r_settle.catalog import sha,put,table,relative,check,require

MOTION=Path('视觉/异步感知闭环01')
TREES=[MOTION,MOTION.with_name('图像交付核对01'),MOTION.with_name('地面留出01'),
       Path('原厂策略闭环/轮轴误差归因01')]
PREFIX=['motion','clock','ground','wheel']
KEYS={'核对-full/任务':'runs','核对-full/到位':'receipts','核对-full/恢复':'resumes','核对-full/点检':'lights',
      '核对-tail/任务':'tail','核对-compare/任务':'budgets','核对-failure/任务':'faults','物理子步':'substeps',
      '三轴余量/复验':'margin','静立/静立':'stand','启动跟踪/启动跟踪':'denials',
      'recorded/校时':'phases','recorded/相邻':'intervals','recorded/运动接入':'recorded','recorded/预算':'timing',
      '任务':'routes','横穿压力/任务':'stress','回执':'acks','逐帧时钟':'frame','原片':'images',
      '逐对预算':'budget','分组':'scores','逐窗':'windows','方向':'direction','首拍':'first','分轴':'per_axis'}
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
        for name,cols,count in [('motion_runs','site,model',120),('motion_receipts','site,model,"index"',2684),
               ('motion_resumes','site,model',120),('motion_recorded','site,model,mode,seq',48),
               ('motion_faults','site,model,"case"',56),('motion_substeps','site,model,part,ms',2896),
               ('motion_stand','surface,model,mode',30),('ground_routes','site,model,surface,rule',80),
               ('ground_stress','site,model,surface,rule',8),('artifacts','path',3128)]:
            cx.execute(f'create unique index ix_{name} on {name}({cols})')
            require(cx.execute(f'select count(*) from {name}').fetchone()==(count,),name)
        require(cx.execute("select count(*) from motion_runs r where complete=1 and not exists "
           "(select 1 from motion_substeps s where s.trace=r.trace and s.part='full' and s.pass_xyz=0)"
           ).fetchone()==(117,),'coverage')
        require(cx.execute('pragma integrity_check').fetchone()==('ok',),'database')
    print(dict(tables=len(sources)+3,files=len(files),csv_rows=sum(r['rows'] for r in sources),sha256=sha(db)))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
