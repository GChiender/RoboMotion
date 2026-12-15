"""Cross-check read-only indexes. Never sign in or read remote archives."""
import csv,hashlib,json,re,sqlite3,sys
from pathlib import Path
from collections import Counter,defaultdict
from contextlib import closing
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
PROJECT=HERE.parents[2]
BATCH=PROJECT/'unit_tests/task_p30w_s2r_sameworld/main'
SOURCE=(Path.home() / 'Workspace/RoboDog/实验/P30W_运动采集')
GROUP={
    'A':'步控_20261211T092739_087264209Z',
    'B':'步控_20261212T020144_818778464Z',
    'C':'步控_20261212T022002_376950376Z',
    'S0':'静态只读_20261212T092625Z',
    'S1':'静态双摄_20261212T092827Z',
    'P':'三圈前检_20261212T095912Z',
    'D':'手动双向三圈_20261212T100859Z'}

def regular(p):
    if p.resolve()!=p or not p.is_file():raise ValueError('not a canonical file')
    return p

def sha(p):
    before=regular(p).stat()
    with p.open('rb') as f:
        h=hashlib.sha256()
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    after=regular(p).stat()
    if before.st_mtime_ns!=after.st_mtime_ns or before.st_size!=after.st_size or before.st_ino!=after.st_ino:
        raise ValueError('modified during verification')
    return h.hexdigest()

def classify(p,relative,keys):
    size=regular(p).stat().st_size
    if size not in keys:return ('no_length','')
    h=sha(p);paths=keys[size].get(h,set())
    if not paths:return ('no_content',h)
    return ('same' if relative in paths else 'renamed',h)

ROLES={'raw':'main','定向遥测/raw':'tap','定向遥测实录/raw':'direct','独立遥测链路/raw':'secondary'}
DIRECTORIES=(*ROLES,'同步影像/video0','同步影像/video2')

def kinds(name):
    directory,_,leaf=name.rpartition('/')
    if directory in ROLES:
        if re.fullmatch(r'[0-9]{6}\.jsonl\.gz',leaf):return ROLES[directory]
        if re.fullmatch(r'[0-9]{6}\.jsonl\.gz\.partial',leaf):return 'partial'
    if directory in DIRECTORIES[-2:] and re.fullmatch(r'[0-9]{7}\.(mjpg|jsonl)',leaf):
        return 'v'+directory[-1]+('_image' if leaf.endswith('.mjpg') else '_index')
    return None

def alias(lookup,identifier,session):
    if not identifier:return 'unknown'
    return lookup.setdefault(identifier,'G'+str(len(lookup)+1))

def wal_snapshot(image,wal):
    """Replay valid SQLite frames until last commit in RAM. Never open source for write."""
    import struct
    if len(wal)<32:raise ValueError('short WAL header')
    magic,version,page,_,salt1,salt2,h1,h2=struct.unpack_from('>8I',wal)
    if (version!=3007000 or magic not in (0x377f0682,0x377f0683)
            or page<512 or page>65536 or page&(page-1)):
        raise ValueError('unknown WAL type')
    pair=struct.Struct('<II' if magic==0x377f0682 else '>II')
    def roll(data,a=0,b=0):
        for i,j in pair.iter_unpack(data):
            a=(a+i+b)&0xffffffff
            b=(b+j+a)&0xffffffff
        return a,b
    if roll(wal[:24])!=(h1,h2):raise ValueError('bad header checksum')
    frames=[]
    commit=length=0
    for offset in range(32,len(wal)-page-23,page+24):
        number,new_size,s1,s2,a,b=struct.unpack_from('>6I',wal,offset)
        if (s1,s2)!=(salt1,salt2) or number==0:break
        h1,h2=roll(wal[offset:offset+8],h1,h2)
        h1,h2=roll(wal[offset+24:offset+24+page],h1,h2)
        if (h1,h2)!=(a,b):break
        frames.append((number,offset+24))
        if new_size:
            commit=len(frames)
            length=new_size*page
    if not commit or length>len(image)+len(wal):raise ValueError('no usable commit')
    data=bytearray(image[:length])
    if length>len(data):data.extend(bytes(length-len(data)))
    for number,offset in frames[:commit]:
        if number*page<=length:data[(number-1)*page:number*page]=wal[offset:offset+page]
    data[18:20]=b'\x01\x01'  # temporary rollback format for SQLite deserialize in RAM
    return data,commit

def pair(r,values):
    """Check frame identity and timing arithmetic without decoding private images or telemetry."""
    camera=r['camera']
    key=(camera,int(r['epoch']),int(r['sequence']))
    offset,length,t,status=values[key]
    if (int(r['offset_bytes']),int(r['length_bytes']),int(r['board_unix_ns']))!=(offset,length,t):
        raise ValueError('mismatched frame index')
    dt=int(r['imu_board_ns'])-t
    if dt!=int(r['imu_minus_frame_ns']) or int(r['line_1based'])<=0 or not r['raw_file']:
        raise ValueError('invalid match')
    source=r['source']
    matched=r['status']
    if matched=='matched':
        if source=='parent' and (status!='matched' or r['parent_status']!='matched'):
            raise ValueError('parent status conflict')
        if source=='directed' and (status=='matched' or r['direct_status']!='matched'):
            raise ValueError('direct status conflict')
        if source not in ('parent','directed'):raise ValueError('bad source')
    elif matched!='matched_host_jitter' or source!='parent' or r['parent_status']!=matched or status=='matched':
        raise ValueError('unknown or inconsistent status')
    return camera,status,source,matched,abs(dt)

def logical_edges(values):
    out=values.copy()
    for other,main in [('CT443_walk','C160_walk'),('CT1390_walk','C396_walk')]:
        if out.pop(other)!=out[main]:
            raise ValueError('unverified edge duplicate')
    return out

ORIGINAL=SOURCE.parent/'P30W_仿真训练'/GROUP['D']/'备份'
HASHES={'巡检.sqlite3':'2af42d4dd3325fb79f13a94fcc710c7432bd5b705541c9afcd424d698b7c9620',
        '备份目录.sqlite3':'38eafb0c306ba8be8c4504facf3a68cd3b1c41a5194c8d385f55ef998a8c18cb',
        '回读.json':'f4184e846d9a4d9d4576bd6c1d01b9b1876f74c24d90e8f46d1c022881717163',
        '恢复核验.log':'3304fdcf8d78aed35f2f11ce8d4be7b33a3c9e363991f2fc183a40b50fe40ded'}
ROBOT='P30W-C0-HW0D3'
MODEL='9806f99efa7ed5eb1b167761ef654482e6a731e8eacafa6d59b3c80cf23a07a6'
MATCH=('same','renamed','no_length','no_content')

def checked(ok,name):
    if not ok:raise ValueError(name)

def db(p):
    conn=sqlite3.connect(regular(p).as_uri()+'?mode=ro&immutable=1',uri=True)
    conn.execute('pragma temp_store=memory')
    conn.execute('pragma query_only=on')
    return closing(conn)

def check_edges(conn):
    values=defaultdict(list)
    for scene,*row in conn.execute('select scene,joint,status,channel,lower_ms,upper_ms,confirmed_ns,demand_nm from clock_edges order by scene,joint'):
        values[scene].append(row)
    retained=logical_edges(values)
    checked(len(values)==23 and len(retained)==21,'scene counts')
    source=defaultdict(Counter)
    estimates=defaultdict(list)
    for scene,rows in retained.items():
        checked(len(set(r[0] for r in rows))==len(rows)==16,'missing axis')
        action=scene.split('_')[-1]
        for joint,status,*_ in rows:
            source[action,joint][status]+=1
            if status=='estimated':estimates[action,joint].append(scene)
    out=[]
    for (action,joint),stats in sorted(source.items()):
        row=dict(action=action,joint=joint,n=sum(stats.values()))
        for key in ('estimated','ambiguous_command','no_response','no_effective_change','opposite_motion'):
            row[key]=stats[key]
        row['estimated_scenes']='|'.join(estimates[action,joint])
        out.append(row)
    checked(len(out)==64 and sum(r['estimated'] for r in out)==69,'edge counts')
    checked(sum(r['ambiguous_command'] for r in out if r['action'] in ('rise','sit')
                and not r['joint'].endswith('_foot_joint'))==120,'leg ambiguity')
    return out

def index_check(out):
    bound=[]
    for leaf,h in HASHES.items():
        checked(sha(BATCH/leaf)==h,'old archive changed')
        bound.append(dict(group='L65',file=leaf,bytes=(BATCH/leaf).stat().st_size,sha256=h))
    receipt=json.loads((BATCH/'回读.json').read_bytes())
    checked(receipt==json.loads((BATCH/'恢复核验.log').read_bytes().splitlines()[1]),'receipt')
    checked(receipt['sqlite_sha256']==HASHES['巡检.sqlite3'] and not receipt['remote_uploaded'],'layer')
    keys=defaultdict(lambda:defaultdict(set))
    rows=[]
    def metric(category,code,value):
        rows.append(dict(scope=category,metric=code,value=value))
    for k in ('restored_trees','restored_paths','rebuilt_pages','new_paths'):
        metric('L65_receipt',k,receipt[k])
    metric('L65_receipt','remote_uploaded',int(receipt['remote_uploaded']))
    with db(BATCH/'备份目录.sqlite3') as store:
        count=total=0
        for path,size,h in store.execute("select path,bytes,sha256 from objects where kind='payload'"):
            keys[size][h].add(path.split('/原始/',1)[-1])
            count+=1
            total+=size
        for k,v in [('payload_paths',count),('distinct_payloads',sum(map(len,keys.values()))),('payload_bytes',total),
                    ('batches',store.execute('select count(*) from batches').fetchone()[0]),
                    ('payload_refs',store.execute("select count(*) from used u join objects o on u.path=o.path where o.kind='payload'").fetchone()[0]),
                    ('named_pt_onnx',store.execute("select count(*) from objects where path like '%.pt' or path like '%.onnx'").fetchone()[0])]:
            metric('L65_catalog',k,v)
    with db(BATCH/'巡检.sqlite3') as src:
        count=total=hits=0
        distinct=set()
        for size,h in src.execute('select bytes,sha256 from files'):
            count+=1;total+=size
            distinct.add((size,h))
            hits+=h in keys.get(size,{})
        checked(hits==count==receipt['restored_paths'],'missing content')
        for k,v in [('paths',count),('distinct_content',len(distinct)),('matched_content_paths',hits),('bytes',total)]:
            metric('L65_project_index',k,v)
        for k,v in zip(['layouts','families','unique_grid_cm'],src.execute('select count(*),count(distinct family),count(distinct grid_cm) from series_worlds').fetchone()):
            metric('series_worlds',k,v)
        for k,v in zip(['layouts','families','first_finishes','second_finishes','stations','eligible','tape_exhausted'],
                       src.execute('select count(*),count(distinct family),sum(complete>=1),sum(complete>=2),sum(stations),sum(eligible),sum(tape_exhausted) from tour_map').fetchone()):
            metric('tour_map',k,v)
        for name in ('n_training','pivot_training','clock_edges'):
            metric(name,'rows',src.execute('select count(*) from '+name).fetchone()[0])
        out['时延证据']=check_edges(src)
    # For PostgreSQL the restore receipt reports row counts. Do not unpack personal logs.
    pg=ORIGINAL/'PostgreSQL'
    saved=json.loads(regular(pg/'restore.json').read_bytes())
    checked(saved['state']=='local_restore_verified','PostgreSQL receipt')
    for k in ('runs','imu','joints','events'):
        metric('PostgreSQL_D_receipt',k,saved['rows'][k])
    for leaf in ['schema.json','restore.json','imu.copy.txt.gz','runs.copy.txt.gz','events.copy.txt.gz','joints.copy.txt.gz',
                 '双路逐帧IMU索引.csv','接收边沿.npz','全场母源.npz']:
        file=(ORIGINAL if leaf.endswith(('.csv','.npz')) else pg)/leaf
        h=sha(file)
        checked(h in keys.get(file.stat().st_size,{}),'database object missing')
        bound.append(dict(group='D_PostgreSQL' if file.parent==pg else 'D_backup',file=leaf,bytes=file.stat().st_size,sha256=h))
    out['索引对账']=rows
    out['冻结证据']=bound
    return keys

def camera_rows(folder,code,lookup,out):
    p=folder/'同步影像/时间对齐/逐帧IMU.sqlite3'
    if not p.is_file():
        return 0,0,0,0,0,'none'
    wal=Path(str(p)+'-wal')
    size=regular(wal).stat().st_size if wal.exists() else 0
    commit=0
    with db(p) as main:
        first=main.execute('select count(*) from frames').fetchone()[0]
    if size:
        before=[fp.stat().st_mtime_ns for fp in (p,wal)]
        image,commit=wal_snapshot(p.read_bytes(),wal.read_bytes())
        checked(before==[fp.stat().st_mtime_ns for fp in (p,wal)],'database changed')
        con=sqlite3.connect(':memory:')
        con.deserialize(image)
        del image
        con.execute('pragma temp_store=memory')
        con.execute('pragma query_only=on')
        checked(con.execute('pragma quick_check').fetchall()==[('ok',)],'review in-memory WAL')
        source=closing(con)
    else:
        source=db(p)
    with source as conn:
        cameras=set()
        count=matches=0
        query=('select camera,boot_id,status,count(*),count(nearest_id) from frames '
               'group by camera,boot_id,status order by camera,min(v4l2_mono_ns),status')
        for camera,ident,status,n,linked in conn.execute(query):
            checked(camera in ('video0','video2') and status.isidentifier(),'camera')
            group=alias(lookup,ident,code)
            cameras.add(group)
            out.setdefault('逐帧状态',[]).append(dict(group=code,camera=camera,board_epoch=group,status=status,
                                                      frames=n,with_nearest_id=linked))
            count+=n
            if status=='matched':matches+=n
        if code=='D':
            values={(c,e,i):(off,length,stamp,status) for c,e,i,off,length,stamp,status in conn.execute(
                'select camera,camera_epoch,sequence,offset_bytes,length_bytes,board_unix_ns,status from frames')}
            checked(len(values)==count,'repeated frame')
            relatives=defaultdict(list)
            with regular(ORIGINAL/'双路逐帧IMU索引.csv').open(newline='') as f:
                for row in csv.DictReader(f):
                    camera,status,source,matched,dt=pair(row,values)
                    relatives[camera,status,source,matched].append(dt)
                    del values[camera,int(row['epoch']),int(row['sequence'])]
            checked(not values,'partial frame coverage')
            out['双摄复核']=[dict(camera=c,base_status=s,pair_source=src,final_status=st,frames=len(delay),
                               max_abs_dt_ns=max(delay),p95_abs_dt_ns=sorted(delay)[(95*len(delay)-1)//100])
                           for (c,s,src,st),delay in sorted(relatives.items())]
    return first,count,matches,size,commit,'|'.join(sorted(cameras))

def recording_check(keys,out):
    root_names={p.name for p in SOURCE.iterdir() if not p.is_symlink() and (p/'session.json').is_file()}
    checked(root_names==set(GROUP.values()),'session scope changed')
    camera_lookup={}
    for g,name in GROUP.items():
        folder=SOURCE/name
        info=json.loads(regular(folder/'session.json').read_bytes())
        checked(info['device']==ROBOT and info['urdf_sha256']==MODEL,'device or URDF mismatch')
        files=defaultdict(Counter)
        states={}
        stems=defaultdict(set)
        for directory in DIRECTORIES:
            place=folder/directory
            if not place.is_dir():continue
            checked(place.resolve()==place,'untrusted folder')
            if directory in ROLES:
                states[ROLES[directory]]=json.loads(regular(place.parent/'capture.json').read_bytes())['state']
            for p in place.iterdir():
                rel=str(p.relative_to(folder))
                role=kinds(rel)
                if not role:continue
                result,_=classify(p,rel,keys)
                files[role]['count']+=1
                files[role]['bytes']+=p.stat().st_size
                files[role][result]+=1
                if role.startswith('v'):stems[role].add(p.stem)
        for camera in ('v0','v2'):
            checked(stems[camera+'_image']==stems[camera+'_index'],'unpaired camera chunks')
        total=Counter()
        for role,stats in sorted(files.items()):
            out.setdefault('实录覆盖',[]).append(dict(group=g,role=role,state=states.get(role,'unsealed' if role=='partial' else 'paired'),
                                                  count=stats['count'],bytes=stats['bytes'],**{k:stats[k] for k in MATCH}))
            if role!='partial':total.update(stats)
        first,count,matches,size,commit,board=camera_rows(folder,g,camera_lookup,out)
        out.setdefault('实录分组',[]).append(dict(group=g,session=name,main_state=states['main'],
                     files=total['count'],bytes=total['bytes'],**{k:total[k] for k in MATCH},partial=files['partial']['count'],
                     camera_boot=board,base_frames=first,committed_frames=count,matched=matches,wal_bytes=size,
                     wal_last_commit=commit))
    groups=out['实录分组']
    checked(sum(r['files'] for r in groups)==4348 and sum(r['same'] for r in groups)==140,'raw counts')
    checked(sum(r['renamed'] for r in groups)==0,'check renamed contents')

def encoded(rows):
    import io
    buf=io.StringIO()
    w=csv.DictWriter(buf,fieldnames=list(rows[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(rows)
    return buf.getvalue().encode('utf-8')

def main(mode):
    checked(mode in ('make','verify') and hasattr(sqlite3.Connection,'deserialize'),'use Python 3.11+ with SQLite deserialize')
    out={}
    keys=index_check(out)
    recording_check(keys,out)
    folder=HERE/'正式'
    if mode=='make':folder.mkdir(exist_ok=True)
    for label,data in sorted(out.items()):
        path=folder/(label+'.csv')
        raw=encoded(data)
        if mode=='make':
            with path.open('xb') as f:f.write(raw)
        checked(regular(path).read_bytes()==raw,'report drift')
        print(label,len(data),hashlib.sha256(raw).hexdigest())
    return out
if __name__=='__main__':
    main(sys.argv[1])
