"""Join frozen scores by artifact, session, phase and axis. No synthetic samples counted as real."""
import csv,json,sys,sqlite3
from pathlib import Path
from .support import require,sha
from .rotate import csv_out

GROUPS=['轮地敏感性','被动阻力','前髋分离','A场连贯性','对角支撑','合并复核']
SCENES=['地形复核01','坡面调速01','同刻横穿01','恢复复核01']
MOTION='原厂策略闭环/髋轴与角速度01'


def index(rows,fields):
    keyed={tuple(r[f] for f in fields):r for r in rows}
    require(len(keyed)==len(rows),'duplicate')
    return keyed


def relative(x):
    path=Path(x)
    require(path.parts and '..' not in path.parts and not path.is_absolute(),'relative path')
    return path


def load(path):
    return json.loads(path.read_text())


def csv_in(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def motion(root):
    stages=[];axes=[]
    keys=['segment','model','phase','joint']
    for g in GROUPS:
        folder=root/g
        vals=index(csv_in(folder/'分段逐轴.csv'),keys)
        timings=index(csv_in(folder/'边沿时延.csv'),keys)
        require(vals.keys()==timings.keys(),'unmatched rows')
        for name,model in sorted({k[:2] for k in vals}):
            doc=load(folder/(name+'_'+model+'.json'))
            path=relative(doc.get('source_folder',g))/relative(doc.get('trace',name+'_'+model+'.npz'))
            require(sha(root/path)==doc['trace_sha256'],'snapshot changed')
            for phase,q in doc['scores'].items():
                row=dict(batch=g,segment=name,model=model,phase=phase)
                lines=[key for key in vals if key[:3]==(name,model,phase)]
                require(len(lines)==16,'axes')
                for key in lines:
                    axes.append(dict(batch=g,**{**vals[key],**timings[key]}))
                count=sum(vals[k]['passed']=='True' for k in lines)
                require(count==q['passed_axes'],'scores')
                stages.append(dict(**row,axes=count,trajectory_pass=int(q['passed']),worst_leg_rad=max(q['leg_rad']),
                    worst_wheel_rad_s=max(q['wheel_rad_s']),gyro_x=q['gyro_rad_s'][0],gyro_y=q['gyro_rad_s'][1],
                    gyro_z=q['gyro_rad_s'][2],gravity_deg=q['gravity_rmse_deg'],gravity_peak_deg=q['gravity_max_deg'],
                    yaw_deg=q['yaw_rmse_deg'],pairs=sum(bool(timings[k]['real_minus_sim_ms']) for k in lines),
                    strict_pairs=sum(timings[k]['interval_within_4ms']=='True' for k in lines),
                    start_ns=q['start_ns'],stop_ns=q['stop_ns'],source=path.as_posix(),digest=doc['trace_sha256']))
    require(len(axes)==16*len(stages) and len(stages)==380,'coverage')
    return stages,axes


def plans(vision):
    output=[]
    for g,table,flag,num in zip(SCENES,['逐试次.csv','复验/逐试次.csv','核验/逐圈.csv','laps.csv'],
                         ['grade_pass','strict','qualified_pass','truth_pass'],[72,40,32,16]):
        p=vision/g
        rows=csv_in(p/table)
        require(len(rows)==num,'laps')
        rec=g==SCENES[3]
        if rec:meta={(r['case'],r['layout'],r['sign']):r for r in load(p/'runs.json')}
        for r in rows:
            if rec:
                x=meta[r['case'],r['layout'],int(r['sign'])]
                f=relative(x['folder'])/(r['layout']+'.npz')
                digest=x['trajectory']
                require(x['decision']==sha(p/f.with_suffix('.json')),'decisions')
            else:
                f=relative(r['trace'])
                digest=r['trace_sha256']
            require(sha(p/f)==digest,'lap hash')
            stopped=rec and r['case']!='confirmed'
            eligible=not stopped and bool(int(r.get('admissible',r.get('stimulus','1'))))
            ok=bool(int(r[flag])) and eligible
            require(not int(r['false_accept']) and (not ok or int(r['complete'])),'invalid')
            output.append(dict(batch=g,layout=r['layout'],scenario=r['case'],eligible=int(eligible),
                expected_review=int(stopped),completed=int(r['complete']),qualified=int(ok),
                accepted=int(r['accepted']),false_accept=int(r['false_accept']),sim_s=float(r['sim_s']),
                max_dev_mm=float(r.get('peak_path_mm') or r['peak_dev_mm']),source=(Path(g)/f).as_posix(),digest=digest))
    return output


def turns(root):
    rows=[]
    for name,num in [('原厂转向',32),('转向阻力',6)]:
        data=load(root/name/'scores.json')
        require(len(data)==num,'turns')
        for x in data:
            path=relative(name)/relative(x.get('trace') or x['file'])
            require(sha(root/path)==x['sha256'],'turn trace')
            rows.append(dict(batch=name,trial=x['group'] if 'group' in x else 1+x['split'],
                model=str(x['model']) if 'model' in x else 'loss_'+str(x['loss']),
                axes=x['pass_count'],worst_wheel_rad_s=x['worst_wheel_rmse'],worst_leg_rad=x['worst_leg_rmse'],
                gravity_deg=x['tilt_error_deg'],yaw_deg=x['yaw_rmse_deg'],source=path.as_posix(),digest=x['sha256']))
    return rows


def run(root,out,db):
    a,b=motion(root/MOTION)
    trials=plans(root/'视觉')
    rotations=turns(root/MOTION)
    data={'phases':(a,'batch segment model phase'),'axes':(b,'batch segment model phase joint'),
          'patrol':(trials,'source'),'turns':(rotations,'source')}
    files=['动作分段.csv','关节和时延.csv','巡检试次.csv','动态转向.csv']
    for rows,pk in data.values():index(rows,pk.split())
    out.mkdir()
    with db.open('xb'):pass
    cn=sqlite3.connect(db)
    with cn:
        for (table,(rows,pk)),filename in zip(data.items(),files):
            csv_out(out/filename,rows)
            fields=list(rows[0])
            require(all(n.isidentifier() for n in fields),'column names')
            def dtype(k):
                if k in ('real_ms','sim_ms','real_minus_sim_ms','rmse','limit'):return 'REAL'
                if k in ('passed','sample_within_4ms','interval_within_4ms','command_ns'):return 'INTEGER'
                return {float:'REAL',int:'INTEGER',str:'TEXT'}[type(rows[0][k])]
            schema=','.join('"'+k+'" '+dtype(k) for k in fields)
            cn.execute(f'CREATE TABLE {table} ({schema},PRIMARY KEY ({",".join(pk.split())}))')
            cn.executemany(f'INSERT INTO {table} VALUES({",".join("?" for _ in fields)})',
                    (tuple({'':None,'True':1,'False':0}.get(r[k],r[k]) for k in fields) for r in rows))
    cn.close()
    with sqlite3.connect(db.resolve().as_uri()+'?mode=ro',uri=True) as verify:
        require(verify.execute('pragma integrity_check').fetchall()==[('ok',)],'consistency')
        for table,(rows,pk) in data.items():
            size=verify.execute(f'select count(*) from {table}').fetchone()[0]
            require(size==len(rows),'counts')
            print(table,size)
        print(verify.execute('select batch,sum(accepted),sum(qualified),sum(completed),sum(expected_review) from patrol group by batch').fetchall())


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
