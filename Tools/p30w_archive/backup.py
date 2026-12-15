"""P30W append-only snapshot and controlled DSM delivery. Uses only the local project config."""
import sys,os,re,json,hashlib,gzip,contextlib,time,csv
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from session import BASE,STORE,RAW,CAP,ID,A,ROOT,RUN,NPZ,DEVICE,conn,check,data_file,identity,sha256_manifest,publish_file,write_json,ar
import nas, delivery
TABLES={'runs':('id','id',1),'joints':('run_id','send_ns',268062),'imu':('run_id','send_ns',107231),'events':('run_id','stream,ts_ns,ordinal',10602)}
DATADIR=ROOT/'PostgreSQL'
DEST='2026-12-12'
NASROOT='/offline/p30w'
def route(rel,group):
    check(group in ('原始','整理','索引','仿真'),'bad group')
    check(not Path(rel).is_absolute() and Path(rel).as_posix()==rel and '..' not in Path(rel).parts and not delivery.PRIVATE.search(rel),'unsafe path')
    image=rel.startswith('同步影像/') or rel.endswith('.mjpg') or any(x in rel for x in ['录像帧位置','逐帧IMU'])
    key=f'{DEST}/{"图像" if image else "运控"}/{RUN}/{group}/{rel}'
    check(nas.ROOT==NASROOT and nas.path_for(key)==NASROOT+'/'+key,'wrong DSM namespace')
    delivery._group(key)
    return key

def check_snapshot(rows):
    return rows=={tab:v[2] for tab,v in TABLES.items()}

def serialize(cur,tab,cols,sort,row_filter,fp=None):
    digest=hashlib.sha256()
    with cur.copy(f'COPY (SELECT {cols} FROM {tab} {row_filter} ORDER BY {sort}) TO STDOUT') as cp:
        for chunk in cp:
            digest.update(chunk)
            if fp is not None: fp.write(chunk)
    return digest.hexdigest()

def snapshot():
    """Export only this run. COPY text, deterministic gzip and exact per-row readback."""
    identity()
    DATADIR.mkdir(mode=0o700,exist_ok=True)
    meta={'run_id':RUN,'capture_id':CAP,'tables':{},'format':'PostgreSQL COPY text, UTF8, UTC; gzip compressed'}
    with conn('p30_reader') as c,c.cursor() as cur:
        cur.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ")
        cur.execute("SET LOCAL statement_timeout='120s'")
        cur.execute("SET LOCAL TIME ZONE 'UTC'")
        cur.execute("SET LOCAL extra_float_digits=3")
        cur.execute("SELECT current_setting('server_version'),sha256 FROM public.runs WHERE id=%s",(RUN,))
        version,sha=cur.fetchone()
        check(sha==ar.checksum(NPZ),'DB not linked to current source')
        meta.update(server=version,sha256=sha)
        for tab,(key,sort,n) in TABLES.items():
            cur.execute("""SELECT attname,format_type(atttypid,atttypmod) FROM pg_attribute
              WHERE attrelid=%s::regclass AND attnum>0 AND NOT attisdropped ORDER BY attnum""",('public.'+tab,))
            fields=cur.fetchall()
            cols=','.join(f[0] for f in fields)
            check(all(re.fullmatch('[a-z0-9_]+',k) for k,t in fields),'unexpected field')
            cur.execute(f'SELECT count(*) FROM public.{tab} WHERE {key}=%s',(RUN,))
            check(cur.fetchone()[0]==n,'record count changed')
            output=DATADIR/(tab+'.copy.txt.gz')
            def emit(f):
                with gzip.GzipFile(fileobj=f,filename='',mode='wb',compresslevel=2,mtime=0) as gz:
                    raw=serialize(cur,'public.'+tab,cols,sort,f"WHERE {key}='{RUN}'",gz)
                    meta['tables'][tab]=dict(rows=n,columns=fields,sort=sort,plain_sha256=raw)
            publish_file(output,emit)
            info=meta['tables'][tab]
            info['sha256']=ar.checksum(output)
            info['bytes']=output.stat().st_size
            print('snapshot',tab,n,info['bytes'],flush=True)
    write_json(DATADIR/'schema.json',meta)
    return validate()

def validate():
    """Restore in isolated session-local temporary tables, no writes to permanent tables."""
    meta=json.loads(ar.regular(DATADIR/'schema.json').read_text())
    check(meta['run_id']==RUN and meta['capture_id']==CAP and set(meta['tables'])==set(TABLES),'invalid snapshot')
    counts={}
    with conn('rl') as c:
        with c.transaction(force_rollback=True),c.cursor() as cur:
            cur.execute("SET LOCAL TIME ZONE 'UTC'")
            cur.execute("SET LOCAL extra_float_digits=3")
            for tab,(key,sort,n) in TABLES.items():
                f=DATADIR/(tab+'.copy.txt.gz')
                details=meta['tables'][tab]
                check(ar.checksum(f)==details['sha256'],'snapshot changed')
                temp='verify_'+tab
                cur.execute(f'CREATE TEMP TABLE {temp} (LIKE public.{tab} INCLUDING ALL) ON COMMIT DROP')
                with gzip.open(f,'rb') as src,cur.copy(f'COPY pg_temp.{temp} FROM STDIN') as cp:
                    for b in iter(lambda:src.read(1024*1024),b''): cp.write(b)
                cur.execute(f"SELECT count(*), count(*) FILTER(WHERE {key}<>%s) FROM pg_temp.{temp}",(RUN,))
                counts[tab],other=cur.fetchone()
                check(not other and counts[tab]==n,'restored wrong run')
                check(serialize(cur,'pg_temp.'+temp,'*',sort,'')==details['plain_sha256'],'restored digest differs')
                print('restored',tab,n,'rows, identical uncompressed COPY',flush=True)
    check(check_snapshot(counts),'restore incomplete')
    write_json(DATADIR/'restore.json',dict(rows=counts,state='local_restore_verified',run_id=RUN,sha256=ar.checksum(DATADIR/'schema.json')))
    return counts

def index_files():
    """Keep the time edges as a lossless typed table; never ship tap source, tags, locks or credentials."""
    import numpy as np
    r=RAW/'定向遥测实录'
    fmt=json.loads((r/'session.json').read_text())
    check(fmt['edge_struct']=='<BQQQQQQ' and fmt['parent_capture_id']==CAP,'unexpected edge layout')
    b=ar.regular(r/'接收边沿.bin')
    check(b.stat().st_size%49==0,'partial journal')
    fields=fmt['edge_fields']
    check(len(fields)==7 and fields[0]=='topic_index' and fields[-1]=='host_receive_monotonic_ns','edge header mismatch')
    dt=np.dtype(list(zip(fields,['u1']+['<u8']*6,strict=True)))
    table=np.memmap(b,dtype=dt,mode='r')
    check(table.dtype.itemsize==49 and np.all(table[fields[0]]<3),'edge layout')
    target=ROOT/'接收边沿.npz'
    publish_file(target,lambda f:np.savez_compressed(f,edges=table))
    with np.load(target,allow_pickle=False) as bundle:
        check(hashlib.sha256(bundle['edges'].tobytes()).hexdigest()==ar.checksum(b),'edge roundtrip failed')
    def csv_payload(dst):
        import shutil
        with gzip.open(ar.regular(A/'双路逐帧IMU索引.csv.gz'),'rb') as src:shutil.copyfileobj(src,dst)
    publish_file(ROOT/'双路逐帧IMU索引.csv',csv_payload)
    publish_file(ROOT/'采集说明.txt',lambda f:f.write(ar.regular(A/'采集说明.md').read_bytes()))
    return [ROOT/'双路逐帧IMU索引.csv',target,ROOT/'采集说明.txt']

def collect():
    identity()
    sha=sha256_manifest(RAW,A/'原始文件.sha256')
    extra=sha256_manifest(A,A/'整理文件.sha256')
    check(len(sha)==174 and len(extra)==86,'unexpected recording manifests')
    check(ar.checksum(ROOT/'全场母源.npz')==json.loads((ROOT/'全场解析.json').read_text())['sha256'],'changed NPZ')
    rows=[]
    for name in sorted(sha):
        if data_file(name):rows.append((RAW/name,route(name,'原始')))
    grouped=re.compile(r'(?:directed_report|dual_real|physical|readback|动作目录)\.json|主操作段_原频率\.npz|手动旋转实测\.png|按动作/(?:0[1-7]_[\u4e00-\u9fff]+)/(?:(?:arbitrated_se2|raw|录像帧位置|逐帧IMU)\.jsonl\.gz|(?:arbitration_gaps|手柄原包|缺口)\.jsonl|(?:分段说明|manifest)\.json|video[02]\.mjpg)')
    for name in sorted(extra):
        if grouped.fullmatch(name): rows.append((A/name,route(name,'整理')))
    check(sum(p.suffix=='.mjpg' for p,k in rows)==32,'incomplete clips')
    check(sum(name.startswith('raw/') and name.endswith('.jsonl.gz') for name in sha)==27,'primary stream missing')
    check(sum(name.startswith('定向遥测实录/raw/') and name.endswith('.jsonl.gz') for name in sha)==77,'direct stream missing')
    check(sum(p.is_relative_to(A) for p,k in rows)==83,'unrecognized derivatives')
    for path in [NPZ,ROOT/'全场解析.json',DATADIR/'restore.json',DATADIR/'schema.json',
                 *(DATADIR/(tab+'.copy.txt.gz') for tab in TABLES),*index_files()]:
        rows.append((path,route(str(path.relative_to(ROOT)),'索引')))
    return rows

def attest(rows):
    entries=[]
    for file,key in rows:
        check(nas.path_for(key).startswith(NASROOT+'/'),'wrong path')
        digest=ar.checksum(file)
        entries.append(dict(relative_to_authorized_root=key,bytes=file.stat().st_size,sha256=digest))
    return dict(capture_id=CAP,run_id=RUN,destination=nas.ROOT,count=len(entries),
                total_bytes=sum(v['bytes'] for v in entries),entries=entries)

class Trial:
    """Strictly local destination for integration checks; no DSM contacts or production receipts."""
    def __init__(self,root):self.root=root
    def target(self,key):
        nas.path_for(key)
        dest=ar.checked(self.root/key)
        check(dest.is_relative_to(self.root),'unsafe rehearsal destination')
        return dest
    def check(self,key):
        dest=self.target(key)
        if not dest.exists():return None
        return dest.stat().st_size,ar.checksum(dest)
    def add(self,key,source):
        import shutil
        dest=self.target(key)
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.open('xb') as out,ar.regular(source).open('rb') as src:
            shutil.copyfileobj(src,out,1024*1024)

def rehearse():
    preview(ROOT,collect())

def preview(folder,rows):
    import tempfile
    plan=attest(rows)
    write_json(folder/'待传清单.json',plan)
    print('local preview only',plan['count'],plan['total_bytes'],flush=True)
    with tempfile.TemporaryDirectory(dir=ROOT) as td:
        local=Path(td)
        trial=Trial(local/'storage')
        report=delivery.deliver(trial,rows,local/'offline-receipts',progress=lambda line:print(line.replace('远端','本地演练')))
        check(report['uploaded']==len(rows) and report['state']=='verified','rehearsal failed')
        summary=dict(state='offline_rehearsal_verified',remote_uploaded=False,
                     file_count=report['file_count'],total_bytes=report['total_bytes'],manifests=report['manifests'],
                     manifest_sha256=report['manifest_sha256'],expected_plan_sha256=ar.checksum(folder/'待传清单.json'))
        write_json(folder/'本地只增回读.json',summary)
        print(json.dumps(summary,ensure_ascii=False))

def audited(folder,rows):
    plan=json.loads(ar.regular(folder/'待传清单.json').read_text())
    test=json.loads(ar.regular(folder/'本地只增回读.json').read_text())
    check(test['state']=='offline_rehearsal_verified' and attest(rows)==plan
          and test['expected_plan_sha256']==ar.checksum(folder/'待传清单.json'),'本机内容变化')
    return folder,rows,test

SIM_GROUPS={'原厂策略闭环','物理回放','视觉','视觉运动闭环','转向模型','运动策略','双摄惯导闭环','验收'}
SIM_EXT={'.json','.csv','.jsonl','.npz','.txt','.md','.png'}
SIM_GROUP_EXT={'双摄惯导闭环':{'.json','.npz'},'验收':{'.md','.json','.csv','.png'}}

def sim_key(rel,digest):
    name=Path(rel)
    check(re.fullmatch('[0-9a-f]{64}',digest) and len(name.parts)>=2 and name.parts[0] in SIM_GROUPS
          and (name.suffix in SIM_GROUP_EXT.get(name.parts[0],SIM_EXT) or name.name=='SHA256SUMS')
          and not re.search('凭据|密码|密钥|令牌|私钥|授权|登录|配置|config|passwd|cookie',rel,re.I),
          'unsupported simulation artefact')
    route(rel,'仿真')
    ext='.txt' if name.name=='SHA256SUMS' or name.suffix=='.md' else name.suffix
    return route('对象/'+digest+ext,'仿真')

def inspect_png(source):
    import struct,zlib
    with source.open('rb') as stream:
        check(stream.read(8)==b'\x89PNG\r\n\x1a\n','invalid PNG header')
        seen=set()
        while True:
            n,kind=struct.unpack('>I4s',stream.read(8))
            check(n<64*1024*1024,'unexpected PNG chunk')
            data=stream.read(n)
            check(len(data)==n and zlib.crc32(kind+data)==int.from_bytes(stream.read(4),'big'),'bad PNG CRC')
            check(kind not in (b'zTXt',b'iTXt',b'eXIf',b'iCCP'),'unsupported image metadata')
            if kind==b'tEXt':check(data.startswith(b'Software\0') and not ar.sensitive(data),'unexpected PNG text')
            seen.add(kind)
            if kind==b'IEND':
                check(not n and b'IDAT' in seen and b'IHDR' in seen and not stream.read(1),'invalid PNG')
                return

def inspect_sim(source):
    import numpy as np
    source=ar.regular(source)
    if source.name=='SHA256SUMS' or source.suffix=='.md':
        check(not ar.sensitive(source.read_bytes()),'unsafe text')
    else:ar.scan(source)
    if source.suffix=='.npz':
        with np.load(source,allow_pickle=False) as f:
            for field in f:
                check(not delivery.PRIVATE.search(field),'private array name')
                a=f[field]
                check(a.dtype.kind in 'bfiuUS','unsupported array type')
                if a.dtype.kind in 'US':
                    check(all(not ar.sensitive(str(v).encode()) and not delivery.PRIVATE.search(str(v))
                              for v in a.flat),'private array value')
    elif source.suffix=='.png':
        inspect_png(source)
    elif source.suffix=='.json':
        json.loads(source.read_text())
    elif source.suffix=='.jsonl':
        with source.open() as stream:
            for line in stream:json.loads(line)

def data_version(index):
    return hashlib.sha256(delivery._encode(index)).hexdigest()

def frozen(key):
    return ROOT/'.仿真对象'/Path(key).name

def sim_rows(folder):
    manifest=ar.regular(folder/'仿真索引.json')
    index=json.loads(manifest.read_text())
    check(index['run_id']==RUN and index['capture_id']==CAP and data_version(index)==folder.name,'wrong index')
    rows={}
    for entry in index['files']:
        digest=entry['sha256']
        key=sim_key(entry['source'],digest)
        obj=frozen(key)
        check(entry['destination']==key and ar.checksum(obj)==digest and entry['bytes']==obj.stat().st_size,'object changed')
        rows[key]=obj
    check(rows,'no simulation objects')
    return [(path,key) for key,path in sorted(rows.items())]+[(manifest,route('索引/'+folder.name+'/仿真索引.json','仿真'))]

def sim_batches():
    where=ar.checked(ROOT/'仿真增量')
    if where.is_dir():
        for folder in sorted(where.iterdir()):
            check(re.fullmatch('[0-9a-f]{64}',folder.name),'unknown staging directory')
            yield audited(folder,sim_rows(folder))

def stage_sim():
    import shutil
    files=[]
    base=ar.checked(ROOT.parent)
    ar.checked(ROOT/'.仿真对象').mkdir(mode=0o700,exist_ok=True)
    for group in sorted(base.iterdir()):
        if group.name=='备份':continue
        if group.name not in SIM_GROUPS:
            print('未列入仿真白名单的顶层项已跳过。')
            continue
        for source in sorted(ar.checked(group).rglob('*')):
            if ar.checked(source).is_dir():continue
            rel=source.relative_to(base).as_posix()
            sim_key(rel,'0'*64)
            digest=ar.checksum(source)
            key=sim_key(rel,digest)
            obj=frozen(key)
            if not obj.exists():
                inspect_sim(source)
                with source.open('rb') as src:
                    publish_file(obj,lambda dst:shutil.copyfileobj(src,dst,1024*1024))
            check(ar.checksum(obj)==digest and ar.checksum(source)==digest,'source changed')
            files.append(dict(source=rel,destination=key,sha256=digest,bytes=obj.stat().st_size))
    check(files,'no simulation files')
    for f in files:
        check(ar.checksum(base/f['source'])==f['sha256'],'simulation output changed while staging')
    index=dict(run_id=RUN,capture_id=CAP,files=files)
    version=data_version(index)
    folder=ar.checked(ROOT/'仿真增量'/version)
    folder.mkdir(mode=0o700,exist_ok=True,parents=True)
    write_json(folder/'仿真索引.json',index)
    rows=sim_rows(folder)
    if not (folder/'本地只增回读.json').exists():preview(folder,rows)
    audited(folder,rows)
    text=[f'# P30W 仿真索引 {ID}',f'实机数据库批次 `{RUN}`，设备 `{DEVICE}`。共 {len(files)} 个源文件。',
          '此索引只核实文件和版本，模型精度见各项独立验收报告。','[本批索引](../../本批索引.md) · [冻结版本与 SHA256](仿真索引.json)','']
    text.extend(f"- [{f['source']}](<../../../{f['source']}>)" for f in files)
    publish_file(folder/'仿真索引.md',lambda fp:fp.write(('\n'.join(text)+'\n').encode()))
    print('仿真版本',version,len(files),'个源文件',len(rows)-1,'个唯一对象')
    return version

def original_batches():
    return [audited(ROOT, collect()), *sim_batches()]


def check_all():
    """Verify every intended file and rehearsal receipt offline. No DSM object is created."""
    import patrol_queue
    with patrol_queue.complete(original_batches()) as batches:
        print('仅本机预检通过', len(batches), '组，未连接群晖。')




def upload(*args, **kwargs):
    raise RuntimeError("The public source distribution contains offline archive checks only.")
