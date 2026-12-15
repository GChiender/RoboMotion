"""Rebuild the six-tree index from local archived objects. No dependence on live databases."""
import json,csv,sys,sqlite3,re
from pathlib import Path
import numpy as np
from s2r_rgb.inputs import require,sha,write
from s2r_recheck.rotate import csv_out
MOTION=Path('原厂策略闭环/轮轴响应01')
PARTS=MOTION.with_name('指令分解01')
VISUAL=[Path('视觉')/n for n in ('制动辨识01','制动外推01','双模型制动01','时效分解01')]
TREES=[MOTION,PARTS,*VISUAL]


def relative(x):
    p=Path(x)
    require(not p.is_absolute() and '..' not in p.parts and p.parts,'outside')
    return p


def check(rows,cols):
    require(len(rows) and len({tuple(r[k] for k in cols) for r in rows})==len(rows),'duplicate or missing index')
    return rows


def read(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def load(p):return json.loads(p.read_text())


def digest(root,d,name,row):
    rel=d/relative(name)
    f=root/rel
    require(f.resolve().is_relative_to(root.resolve()) and not f.is_symlink() and sha(f)==row,'source changed')
    return str(rel)


def autonomous(root):
    rows=[]
    groups=[(PARTS,'physical.json'),(MOTION/'整机迁移','scores.json'),(MOTION/'整段核验','policy.json'),(MOTION/'整段辨识','policy.json')]
    for d,file in groups:
        results=load(root/d/file)
        if d==PARTS:results=results['scores']
        for v in results:
            path=digest(root,d,v.get('file',v.get('source')),v['sha256'])
            for n,r in zip(v['joint_order'],v['per_axis_rmse_rad_or_rad_s'],strict=True):
                rows.append(dict(batch=d.name,site=v.get('base','sr9'),profile=v.get('key',v.get('variant')),pair=v['group'],
                    joint=n,unit='rad/s' if n.endswith('_foot_joint') else 'rad',rmse=r,passed=v['pass_count'],
                    yaw=v['yaw_rmse_deg'],tilt=v['tilt_error_deg'],gyro=max(v['gyro_xyz_rmse']),trace=path))
    return rows


def short(root):
    rows=[]
    for folder,file in [('短程对照','分段积分.csv'),('腿轴辨识','锁定评估.csv')]:
        where=MOTION/folder
        for r in read(root/where/file):
            trace=digest(root,where,r['file'],r['sha256'])
            with np.load(root/trace) as f:
                x=f['q_or_v_error']
                require(len(x)==int(r['n'])==int(r['n_windows'])*100 and np.all(np.diff(f['ns'])>0),'clock')
                t= f['ns'].reshape(-1,100)-f['start_ns'][:,None]
                for sample in (10,25,50,100):
                    axis=np.sqrt(np.mean(x.reshape(-1,100,16)[:,:sample]**2,axis=(0,1)))
                    if sample==100:require(int(r['passed'])==sum(axis<=np.tile([.02,.02,.02,.15],4)),'axis total')
                    for n,v in enumerate(axis):
                        name=('FL','RL','FR','RR')[n//4]+'_'+('hip','thigh','calf','foot')[n%4]+'_joint'
                        limit=.15 if n%4==3 else .02
                        rows.append(dict(batch=folder,session=r['source'],model=r.get('key',r.get('tag')),periods=sample,
                            median_ms=float(np.median(t[:,sample-1])/1e6),joint=name,rmse=float(v),limit_value=limit,
                            ok=int(v<=limit),windows=len(t),trace=trace))
    return rows


def grades(root):
    rows=[]
    for d in VISUAL[:3]:
        for r in read(root/d/'逐圈.csv'):
            if r.get('split','').startswith('prior'):continue
            rel=d if d!=VISUAL[2] else d.parent
            trace=digest(root,rel,r['trace'],r['trace_sha256'])
            rows.append(dict(batch=d.name,plant=r.get('model_name','sr9' if d==VISUAL[0] else 'fit1'),
                scene=r['layout'],setting=r['case'],slope=float(r['slope_deg']),terrain=r['terrain'],kd=int(r['kd']),
                eligible=int(r['admissible']),ok=int(r['strict']),accepted=int(r['accepted']),false_accept=int(r['false_accept']),
                reason=r['reason'],trace=trace))
    return rows


def field(t):
    require(re.fullmatch('[A-Za-z_][A-Za-z0-9_]*',t),'column')
    return '"'+t+'"'


def run(root,out,db):
    waves=[];part=[]
    for g in ['整段核验','整段辨识']:
        for r in read(root/MOTION/g/'连续积分.csv'):
            r['file']=digest(root,MOTION/g,r['file'],r['sha256'])
            waves.append(r)
        part.extend(read(root/MOTION/g/'前段对照.csv'))
    tables=dict(roll=(waves,('name','key'),32,'连续转向'),prefix=(part,('name','key','until'),182,'前段'),
        drive=(autonomous(root),('trace','joint'),640,'策略逐轴'),short=(short(root),('trace','periods','joint'),9216,'分时逐轴'),
        support=(read(root/MOTION/'分载核验/逐窗.csv'),('source','key','wheel','begin'),9276,None),
        velocity=(read(root/MOTION/'平动初值/初速对比.csv'),('group','load','mode'),45,None),
        grade=(grades(root),('trace',),208,'巡检制动'),
        predicted=(read(root/PARTS/'stages.csv'),('group','method','stage'),None,None),
        ticks=(read(root/VISUAL[-1]/'ticks.csv'),('tag','stage','phase'),200,None))
    for tag,(rows,key,n,_) in tables.items():
        print(tag,len(rows))
        require(n is None or n==len(rows),'scope '+tag)
        check(rows,key)
    require(not db.exists(),'preserve prior index')
    out.mkdir()
    with sqlite3.connect(db) as con:
        for name,(rows,key,n,label) in tables.items():
            cols=list(rows[0])
            require(all(list(r)==cols for r in rows),'columns')
            if label:csv_out(out/(label+'.csv'),rows)
            kinds={k:'NUMERIC' if all(r[k] in ('',None) or re.fullmatch(r'[-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?',str(r[k])) for r in rows)
                     else 'TEXT' for k in cols}
            fields=','.join(field(c)+' '+kinds[c] for c in cols)
            con.execute('create table '+field(name)+' ('+fields+', primary key ('+','.join(map(field,key))+'))')
            con.executemany('insert into '+field(name)+' values ('+','.join(['?']*len(cols))+')',
                (tuple(None if r[c]=='' else r[c] for c in cols) for r in rows))
            require(con.execute('select count(*) from '+field(name)).fetchone()[0]==len(rows),'counts')
    con.close()
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as con:
        require(con.execute('pragma integrity_check').fetchall()==[('ok',)],'db')
    write(out/'counts.json',{k:len(v[0]) for k,v in tables.items()})


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
