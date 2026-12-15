"""Recover dynamics and patrol indexes from seven immutable experimental directories."""
from pathlib import Path
import sys,sqlite3
from s2r_contact.catalog import require,read,load,sha,write,relative,digest
from s2r_jointloop.catalog import put
from . import catalog as c

MOTION=c.MOTION
SITES=Path('视觉/新增巡检01')
ALARM=Path('视觉/告警挂起01')
PATROL=Path('视觉/整场复核01')
TREES=[*c.TREES,SITES,ALARM,PATROL]
FILES={
    SITES:('extension plan ext_checks ext_receipts ext_resume ext_trial','新增双模型 规划 面板 回执 恢复 逐次'),
    ALARM:('panel_demo panel_detail reboot hold drift','逐次 逐站 重启挑战 延续/追加停稳 延续/相对目标角'),
    PATROL:('mission inspection accepted','任务 点检 接受回执'),
    PATROL/'路径':('layout previous arrivals original_ack section starts','布局 逐圈 三点与返程 逐项回执 逐段 起步复用与轮端需求')
}


def check_outcome(r):
    ack,total,count,station,returned,post=(int(r[f]) for f in ('ack','tasks','checks','alarm_station','returned','hold_ms'))
    if r['outcome']=='complete':require(0<ack==total and count==3 and returned==1 and not station and post==0,'return')
    else:require(r['outcome']=='panel_alarm' and 0<=ack<total and 1<=station==count<=3 and not returned and post>=600,'hold')


def verify_tables(tables):
    original={(r['id'],r['model']):r for r in tables['previous']}
    require(len(original)==len(tables['previous'])==120,'old set')
    counters={}
    for entry in tables['mission']:
        check_outcome(entry)
        k=entry['layout'],entry['model']
        require(k in original and k not in counters,'job')
        source=original[k]
        require(source['trace_sha']==entry['reference_sha'] and source['signed']==entry['reference_ack'] and
                source['passed']=='True' and source['label']==entry['name'],'reference')
        counters[k]=[0,0]
    require(len(counters)==len(original),'paired coverage')
    for i,key in enumerate(['inspection','accepted']):
        for r in tables[key]:
            require(r['pass_window']=='True','truth')
            counters[r['layout'],r['model']][i]+=1
    for r in tables['mission']:
        require(counters[r['layout'],r['model']]==[int(r['checks']),int(r['ack'])],'receipt count')


def run(root,db):
    require(not db.exists(),'existing target')
    data={}
    inputs=[]
    for folder,(tables,stems) in FILES.items():
        for table,stem in zip(tables.split(),stems.split(),strict=True):
            path=folder/(stem+'.csv')
            data[table]=[c.clean(r) for r in read(root/path)]
            inputs.append(dict(table_name=table,path=str(path),rows=len(data[table]),sha256=sha(root/path)))
    data['sources']=inputs
    verify_tables(data)
    trace=[]
    for row in load(root/PATROL/'results.json'):
        rel=PATROL/'natural'/relative(row['name'])
        for p,attr in [(rel/'trace.npz','npz'),(rel/'review.json','decision'),(rel.with_suffix('.jsonl'),'journal')]:
            path=digest(root,p.parent,p.name,row[attr])
            trace.append(dict(trial=row['name'],kind=attr,path=path,sha256=row[attr]))
    require(len(trace)==360,'trace links')
    data['trace']=trace
    with sqlite3.connect(db) as con:
        for name,rows in data.items():put(con,name,rows)
        con.execute('create unique index job on mission(layout,model)')
        con.execute('create unique index job_id on mission(trial)')
        con.execute('create unique index site on layout(digest)')
        con.execute('create unique index station on inspection(trial,station)')
        con.execute('create unique index action on accepted(trial,step)')
        con.execute('create unique index paths on trace(trial,kind)')
        con.execute('''create view comparison as select m.layout,m.name,m.family,m.model,p.gap_mm,p.angle_worst_deg,
                       m.reference_ack,m.ack,m.returned,m.outcome,m.alarm_station,m.hold_motion_mm,m.reference_peak_nm,
                       m.reference_over,m.whole_prefix_equal from mission m join previous p
                       on m.layout=p.id and m.model=p.model and m.reference_sha=p.trace_sha''')
        require(con.execute('select count(*),count(distinct layout),count(distinct family) from comparison').fetchone()
                ==(120,60,30),'coverage')
        require(con.execute('pragma integrity_check').fetchall()==[('ok',)],'database')
    con.close()
    print(len(data),'tables + comparison view',sum(map(len,data.values())),'rows',sha(db))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
