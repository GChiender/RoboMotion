"""Rebuild the four-tree audit including match IDs and trace ownership from restored data alone."""
import sys,sqlite3,math
from pathlib import Path
from s2r_contact.catalog import relative,read,load,write,sha,require,field,csv_out,digest
from s2r_jointloop.catalog import put

MOTION=Path('原厂策略闭环/历史初态01')
PHASE=MOTION.with_name('起转先验01')
CAM=Path('视觉/转向回环01')
LAND=CAM.with_name('制动外推02')
TREES=[MOTION,PHASE,CAM,LAND]
NAMES={
    MOTION:('fast slow predicted_axis predicted visual_id sided_axis sided sided_view autonomous independent_axis '
             'second_grid first_grid model_view fit',
            '开发/fast 开发/slow 复验/逐轴 复验/轨迹 双向复验/视点 双向复验/分轴 双向复验/对照 双向复验/视觉核验 '
            '有界自主/复验 有界自主/逐轴 有界自主/复筛 有界自主/初筛 有界自主/双摄 双向拟合/搜索'),
    PHASE:('grid direction time_axis runs whole initial sensitivity start_grid publication',
           '复验/网格 复验/方向 复验/分时逐轴 复验/轨迹 复验/整段 复验/初相 复验/敏感性 起点 发布时钟'),
    CAM:('vision video0 shift video2 shift_mean stop_sensitivity long_turns loop_summary stereo proposal motion_only accumulated',
         '跨圈复核 video0 时钟敏感度 video2 敏感度汇总 停转敏感度 长转对照 回环汇总 双路回环 回环候选 纯视觉长转 逐帧累计'),
    LAND:('offsets guard false_stop aggregates truth resumes paired',
          '相移/相位 逐次 停稳误判 分组 二次核验 恢复 成对')
}


def clean(row):
    result={k.replace('_-','_minus'):v for k,v in row.items()}
    require(len(result)==len(row) and all(field(k) for k in result),'invalid field')
    return result


def pair(view,model):
    def key(r):return tuple(int(r[k]) for k in ('event','turns','i'))
    index={key(r):r for r in view}
    require(len(index)==len(view),'repeated landmark')
    rows=[]
    covered={}
    for m in model:
        k=key(m)
        require(k in index,'unmatched')
        a=index[k]
        require((m['start_ns'],m['end_ns'],m['source'])==(a['start_ns'],a['return_ns'],a['group']),'clocks')
        tag=m['tag'],m['history']
        keys=covered.setdefault(tag,set())
        require(k not in keys,'duplicate prediction')
        keys.add(k)
        d=float(m['delta'])
        require(math.isfinite(d),'invalid angle')
        if tag==('baseline','reset'):
            require(abs(d-float(a['sr9_error_deg']))<1e-6,'reference mismatch')
        rows.append(dict(source=m['source'],tag=tag[0],history=tag[1],event=k[0],turns=k[1],i=k[2],
                start_ns=a['start_ns'],end_ns=a['return_ns'],degree=a['degree'],imu=float(a['imu_error_deg']),delta=d))
    require(covered and all(v==set(index) for v in covered.values()),'partial coverage')
    return rows


def traces(root,tables):
    records={}
    def add(path,title,h):
        rel=relative(path)
        name=digest(root,rel.parent,rel.name,h)
        old=records.get(name)
        require(old is None or old['sha256']==h,'hash changed')
        records[name]=dict(name=name,series=title,sha256=h)
    for sub,filename in [('复验','原始索引'),('双向复验','文件')]:
        for r in load(root/MOTION/sub/(filename+'.json')):
            add(MOTION/sub/relative(r['file']),sub,r['sha256'])
    for name,d in [('autonomous',MOTION/'有界自主'),('runs',PHASE/'复验')]:
        for r in tables[name]:add(d/relative(r['file']),name,r['sha256'])
    for r in tables['guard']:
        folder={'primary':LAND,'explore':LAND/'复合'}[r['group']]
        add(folder/relative(r['run'])/'trace.npz','guard',r['npz_hash'])
    require(len(records)==164+32+352,'official traces')
    for f in sorted((root/LAND).rglob('*.npz')):
        rel=f.relative_to(root)
        if str(rel) not in records:
            add(rel,'phase_shift' if rel.parts[2]=='相移' else 'interrupted',sha(f))
    for k,n in [('phase_shift',48),('interrupted',61)]:
        require(sum(x['series']==k for x in records.values())==n,'auxiliary trace count')
    return list(records.values())


def run(root,out,db):
    require(not out.exists() and not db.exists(),'target exists')
    tables={}
    sources=[]
    for tree,(names,files) in NAMES.items():
        for name,stem in zip(names.split(),files.split(),strict=True):
            path=tree/(stem+'.csv')
            f=root/path
            require(not f.is_symlink() and f.resolve().is_relative_to((root/tree).resolve()),'link')
            rows=[clean(r) for r in read(f)]
            require(name not in tables and rows,'unreadable table')
            tables[name]=rows
            sources.append(dict(table_name=name,source=str(path),rows=len(rows),sha256=sha(f)))
    require(tables['stereo']==tables['visual_id'] and len(tables['stereo'])==96,'different vision source')
    tables['landmark']=pair(tables['vision'],tables['model_view'])
    tables['artifact']=traces(root,tables)
    tables['source_file']=sources
    check={k:len(v) for k,v in tables.items()}
    require(check['landmark']==576 and check['artifact']==657,'incomplete')
    with sqlite3.connect(db) as con:
        for k,v in tables.items():put(con,k,v)
        con.execute('create unique index loop_key on landmark(tag,history,event,turns,i)')
        con.execute('create unique index trace_key on artifact(name)')
        con.execute('create unique index joint_key on independent_axis(source,history,tag,joint)')
        con.execute('create index prediction_key on predicted(segment,age,model,horizon)')
        require(con.execute('pragma integrity_check').fetchall()==[('ok',)],'database')
    con.close()
    out.mkdir()
    for k in ('source_file','landmark','artifact'):csv_out(out/(k+'.csv'),tables[k])
    write(out/'counts.json',check)
    print(len(sources),'raw tables',len(check),'tables',sum(check.values()),'rows',sha(db))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
