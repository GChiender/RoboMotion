"""Reconstruct the four archive trees' searchable tables, preserving missing values."""
import sys,sqlite3,re
from pathlib import Path
from math import isfinite
from s2r_contact.catalog import relative,require,load,read,digest,check,field,csv_out,write
MOTION=Path('原厂策略闭环/跨速接触01')
PACE=MOTION.with_name('平动观测01')
HOLD=Path('视觉/持续停稳01')
VISION=Path('视觉/交付闭环01')
TREES=[MOTION,PACE,HOLD,VISION]


def confirm(status,val):
    if status=='usable':
        number=float(val)
        require(isfinite(number),'nonfinite')
        return number
    require(val=='','not missing')
    return None


def joint(root):
    rows=[]
    for p in ['跨速积分','整段时序']:
        base=MOTION/p
        for r in load(root/base/'policy.json'):
            rel=digest(root,base,r['file'],r['sha256'])
            cols=['name','tag','phase','delta_ms','pass_count','yaw_rmse_deg','final_error_deg',
                  'worst_leg_rmse','worst_wheel_rmse','tilt_error_deg','tilt_error_peak_deg','stable','peak_drift_m']
            require(len(set(r['joint_order']))==16,'joint schema')
            for n,v in zip(r['joint_order'],r['per_axis_rmse_rad_or_rad_s'],strict=True):
                rows.append(dict(**{k:r[k] for k in cols},joint=n,rmse=v,gyro_max=max(r['gyro_xyz_rmse']),trace=rel))
    return rows


def union(rows):
    cols=dict.fromkeys(k for r in rows for k in r)
    return [{k:r.get(k,'') for k in cols} for r in rows]


def tables(root):
    motion=root/MOTION
    rooms=MOTION/'新增巡检'
    index=read(root/rooms/'布局48.csv')
    require(len({r['geometry'] for r in index})==48,'layout collision')
    trips=read(root/rooms/'巡检.csv')
    for r in trips:r['trace']=digest(root,rooms/r['model'],r['id']+'.npz',r['sha256'])
    points=read(motion/'综合复核/停稳窗口.csv')
    require(sum(int(r['receipts']) for r in trips)==len(points),'receipts')
    clips=[]
    for folder in ['跨速积分','整段时序']:
        for r in read(motion/folder/'连续积分.csv'):
            r['file']=digest(root,MOTION/folder,r['file'],r['sha256'])
            clips.append(r)
    signals=read(motion/'共同时序/峰值筛查.csv')
    for r in signals:confirm(r['status'],r['accepted_ms'])
    guard=union(sum([read(root/HOLD/k) for k in ['逐圈.csv','beacon/锚点对照.csv','guard/逐圈.csv']],[]))
    for r in guard:r['trace']=digest(root,HOLD,r['trace'],r['npz_sha'])
    visual=read(root/VISION/'summary.csv')+read(root/VISION/'routes.csv')
    raw=read(motion/'接触辨识/逐段.csv')
    for r in raw:r['file']=digest(root,MOTION/'接触辨识',r['file'],r['sha256'])
    return {
        'layout':(index,'layout',48,None),
        'patrol':(trips,'id model',18,'巡检轨迹'),
        'receipt':(points,'layout model action',474,None),
        'open_loop':(clips,'name key',16,'整段开环'),
        'closed_loop':(joint(root),'name tag phase joint',672,'自主逐轴'),
        'short':(raw,'source tag',48,None),
        'axis':(read(motion/'接触辨识/逐轴.csv'),'source tag samples joint',3072,None),
        'load':(read(motion/'轮轴反力/逐窗.csv'),'source model leg start',4638,None),
        'velocity':(read(root/PACE/'实录/初值对照.csv'),'group load mode',160,None),
        'start':(read(motion/'综合复核/起点对照.csv'),'source model speed_init',48,None),
        'delay':(signals,'source model channel joint',1024,None),
        'shared':(read(motion/'共同时序/对照.csv'),'source model',16,None),
        'guard':(guard,'trace',216,'复核停稳'),
        'delivery':(visual,'id case method',432,'画面交付'),
        'phase':(read(root/VISION/'phases.csv'),'tag method phase_ms',240,None),
        'cold':(read(root/VISION/'cold.csv'),'tag method',12,None)}


def run(root,out,db):
    data=tables(root)
    for tag,(rows,cols,n,_) in data.items():
        print(tag,len(rows))
        require(len(rows)==n and all(list(r)==list(rows[0]) for r in rows),'scope '+tag)
        check(rows,cols.split())
    require(not db.exists() and not out.exists(),'existing target')
    out.mkdir()
    with sqlite3.connect(db) as con:
        for name,(rows,key,n,label) in data.items():
            cols=list(rows[0])
            if label:csv_out(out/(label+'.csv'),rows)
            def numeric(v):
                return v in ('',None) or re.fullmatch(r'[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?',str(v))
            schema=','.join(field(c)+(' NUMERIC' if all(numeric(q[c]) for q in rows) else ' TEXT') for c in cols)
            con.execute('create table '+field(name)+' ('+schema+', primary key ('+','.join(map(field,key.split()))+'))')
            con.executemany('insert into '+field(name)+' values ('+','.join(['?']*len(cols))+')',
                (tuple(None if r[c]=='' else r[c] for c in cols) for r in rows))
            require(con.execute('select count(*) from '+field(name)).fetchone()[0]==n,'count')
    con.close()
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        require(con.execute('pragma integrity_check').fetchall()==[('ok',)],'database')
        require(con.execute("select count(*) from delay where status!='usable' and accepted_ms is not null").fetchone()==(0,),'null')
    con.close()
    write(out/'counts.json',{k:len(d[0]) for k,d in data.items()})


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
