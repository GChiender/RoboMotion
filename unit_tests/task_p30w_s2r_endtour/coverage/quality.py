"""Standalone, aggregate checks. No write path outside this audit."""
from audit import (BATCH, GROUP, HERE, SOURCE, Counter, alias, checked, db, defaultdict,
                   encoded, regular, sqlite3, sys, wal_snapshot)

def grade(status,verdict,frozen,delta_ns):
    if frozen!=0 or delta_ns is None or abs(delta_ns)>3_000_000:return 'omit'
    if status=='matched':return 'strict'
    if status=='imu_gap' and verdict=='native_adjacent_host_jitter':return 'jitter'
    return 'omit'

def windows():
    with db(BATCH/'巡检.sqlite3') as c:
        out=c.execute("select scene,min(confirmed_ns),max(confirmed_ns) from clock_edges "
            "where scene in ('C160_walk','C396_walk') and status='estimated' group by scene order by scene").fetchall()
    checked(len(out)==2,'expected two motion windows')
    return out

def read_groups(c):
    windows_ns=windows()
    result=defaultdict(list)
    summary=defaultdict(Counter)
    sample_intervals=defaultdict(list)
    first_times={}
    with db(SOURCE/GROUP['B']/'同步影像/时间对齐/逐帧IMU.sqlite3') as b:
        lookup={}
        for boot, in b.execute('select distinct boot_id from frames'):
            alias(lookup,boot,'B')
        checked(len(lookup)==1,'B camera sessions')
    q=('select f.camera,f.boot_id,f.board_unix_ns,f.status,r.verdict,i.frozen,i.send_ns-f.board_unix_ns '
       'from frames f left join imu_gap_board_review r on r.frame_id=f.id '
       'left join imu i on i.id=case when f.status="matched" then f.nearest_id else r.board_nearest_id end')
    for cam,boot,ts,status,verdict,frozen,delta in c.execute(q):
        label=alias(lookup,boot,'C')
        key=cam,label,status,verdict or 'none',grade(status,verdict,frozen,delta)
        result[key].append(abs(delta) if delta is not None else None)
        if ts is None:continue
        for scene,start,end in windows_ns:
            if start-2_000_000_000<=ts<=end+2_000_000_000:
                scope=(scene,cam,label)
                summary[scope][key[-1]]+=1
                if key[-1]=='strict':
                    sample_intervals[scope].append(ts)
                    first_times[scope]=min(abs(ts-start),first_times.get(scope,abs(ts-start)))
    out=[]
    for (cam,label,status,verdict,kind),sample in sorted(result.items()):
        err=[x for x in sample if x is not None]
        out.append(dict(camera=cam,camera_boot=label,status=status,review=verdict,grade=kind,
                   frames=len(sample),imu_refs=len(err),max_abs_dt_ns=max(err,default='')))
    checked(sum(len(z) for z in result.values())==c.execute('select count(*) from frames').fetchone()[0],'join conflicts')
    out2=[]
    for k,counts in sorted(summary.items()):
        scene,cam,label=k
        samples=sorted(sample_intervals[k])
        out2.append(dict(scene=scene,camera=cam,camera_boot=label,frames=sum(counts.values()),
                         strict=counts['strict'],jitter=counts['jitter'],omit=counts['omit'],
                         nearest_strict_to_first_response_ns=first_times.get(k,''),
                         max_strict_frame_gap_ns=max((y-x for x,y in zip(samples,samples[1:])),default='')))
    return {'C场影像质量':out,'步态边沿邻域':out2}

def run(mode):
    checked(mode in ('make','verify'),'expected make or verify')
    p=regular(SOURCE/GROUP['C']/'同步影像/时间对齐/逐帧IMU.sqlite3')
    wal=regular(p.with_name(p.name+'-wal'))
    before=[f.stat().st_mtime_ns for f in (p,wal)]
    data,commit=wal_snapshot(p.read_bytes(),wal.read_bytes())
    checked(before==[f.stat().st_mtime_ns for f in (p,wal)] and commit==416,'WAL snapshot changed')
    c=sqlite3.connect(':memory:')
    try:
        c.deserialize(data)
        del data
        c.execute('pragma query_only=on')
        c.execute('pragma temp_store=memory')
        checked(c.execute('pragma quick_check').fetchall()==[('ok',)],'WAL quick check')
        reports=read_groups(c)
    finally:c.close()
    for name,rows in reports.items():
        content=encoded(rows)
        p=HERE/'正式'/(name+'.csv')
        if mode=='make':
            with p.open('xb') as f:f.write(content)
        checked(regular(p).read_bytes()==content,'changed quality evidence')
        print(name,len(rows),sum(x['frames'] for x in rows))
if __name__=='__main__':
    run(sys.argv[1])
