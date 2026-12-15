"""Offline import of the closed P30W 20261212T100859Z session. No robot interface."""
from collections import Counter, defaultdict
from pathlib import Path
import csv, gzip, json, os, re, sys, tempfile, hashlib
import numpy as np

BASE=(Path.home() / 'Workspace/RoboDog')
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/name) for name in ('p30w_motion','p30_store','robodog_lab/archive')]
import prepare as p
import ingest, archive as ar
STORE=Path.home()/'.local/share/robodog-store'
RUN='p30w-turn-20261212t100859z'
ID='手动双向三圈_20261212T100859Z'
CAP='53db074df5474674804aa45eaf3fbfb1'
RAW=BASE/'实验/P30W_运动采集'/ID
A=BASE/'实验/P30W_动作整理'/ID
ROOT=BASE/'实验/P30W_仿真训练'/ID/'备份'
NPZ=ROOT/'全场母源.npz'
DEVICE='P30W-C0-HW0D3'
EXPECTED={'latentos/joint_state':268062, 'latentos/imu':107231, 'latentos/joint_command_mit':268072, 'latentos/mc/se2_velocity_command':16795}

def check(ok,msg):
    if not ok: raise ValueError(msg)

def align_latest(anchor,times,max_age):
    ix,_,good=p.align(anchor,times,max_age)
    return np.where(good,ix,-1)

def checked_frame(meta,row,offset):
    return (all(meta[k]==int(row[k]) for k in ('offset_bytes','length_bytes','board_unix_ns','sequence'))
            and meta['offset_bytes']==offset and meta['jpeg_markers'] is True and meta['length_bytes']>0)

def data_file(rel):
    return bool(re.fullmatch(r'(?:定向遥测实录/)?(?:raw/\d{6}\.jsonl\.gz|(?:session|capture)\.json|events\.jsonl|三路严格稳定监测/(?:当前状态|通过_\d+)\.json)|同步影像/video[02]/(?:\d{7}\.(?:mjpg|jsonl)|events\.jsonl)|速度控制权/候选速度原包\.jsonl',rel))

def sha256_manifest(root,path):
    result={}
    for line in ar.regular(path).read_text().splitlines():
        sha,rel=line.split('  ./',1)
        check(Path(rel).as_posix()==rel and not Path(rel).is_absolute() and '..' not in Path(rel).parts and rel not in result,'bad manifest')
        check(ar.checksum(root/rel)==sha,'hash mismatch '+rel)
        result[rel]=sha
    return result

def identity():
    a=json.loads((RAW/'session.json').read_text())
    b=json.loads((RAW/'capture.json').read_text())
    check((a['capture_id'],a['device'],a['source_kind'],b['state'])==(CAP,DEVICE,'real','completed'),'capture not closed or wrong device')
    check(b['frames']==EXPECTED and not b['queue_loss_by_topic'] and b['closed_segments']==27,'capture differs')
    return b

def publish_file(path,produce):
    ar.checked(path)
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        tmp=Path(td)/'tmp'
        with tmp.open('xb') as file:
            produce(file)
            file.flush()
            os.fsync(file.fileno())
        if path.exists():check(ar.checksum(path)==ar.checksum(tmp),'different existing file '+path.name)
        else:os.link(tmp,path)

def write_json(path,obj):
    raw=json.dumps(obj,ensure_ascii=False,indent=2,sort_keys=True,allow_nan=False).encode()+b'\n'
    publish_file(path,lambda f:f.write(raw))

def make_npz():
    state=identity()
    sha=sha256_manifest(RAW,A/'原始文件.sha256')
    count=Counter()
    sizes={p.TOPICS[k]:v for k,v in EXPECTED.items()}
    times={k:np.empty((n,4),np.int64) for k,n in sizes.items()}
    data={k:np.empty((n,*p.shared['SHAPE'][k]),np.float64) for k,n in sizes.items()}
    paths=[RAW/'raw'/('%06d.jsonl.gz'%i) for i in range(1,state['closed_segments']+1)]
    check(all(str(f.relative_to(RAW)) in sha for f in paths),'missing raw digest')
    use=Counter()
    for n,(key,(b,w,h,values)) in enumerate(p.packets(paths,None,None,{},use)):
        idx=count[key]
        times[key][idx]=(b,w,h,n)
        data[key][idx]=values
        count[key]+=1
    check(count==sizes and use==EXPECTED,'wrong stream counts')
    for k,t in times.items():
        check(np.all(np.diff(t[:,0])>0) and np.all(np.diff(t[:,2])>=0) and np.isfinite(data[k]).all(),'bad time or values')
    t=times['state']
    out=dict(joint_names=np.array(p.NAMES),send_ns=t[:,0],rx_ns=t[:,1],mono_ns=t[:,2],
        sequence_start=np.r_[True,np.diff(t[:,0])>4_000_000],
        source_manifest_sha256=ar.checksum(A/'原始文件.sha256'))
    for i,k in enumerate(ingest.JOINT_FIELDS):
        v=data['state'][:,:,i]
        if i>=5:
            check(np.array_equal(v,v.astype(np.int64)),'bad status')
            v=v.astype(np.int64)
        out[k]=v
    for key,(fields,shape) in ingest.ALIGNED.items():
        idx=align_latest(t,times[key],p.shared['AGE_MS'][key]*10**6)
        valid=idx>=0
        out[key+'_valid']=valid
        out[key+'_fields']=np.array(fields.split())
        out[key+'_index']=idx
        out[key]=np.full((len(t),*shape),np.nan)
        out[key][valid]=data[key][idx[valid]]
        for col,name in enumerate(['send_ns','rx_ns','mono_ns']):
            out['raw_'+key+'_'+name]=times[key][:,col]
        out['raw_'+key]=data[key]
    out['all_valid']=np.logical_and.reduce([out[k+'_valid'] for k in ingest.ALIGNED])
    publish_file(NPZ,lambda f:np.savez_compressed(f,**out))
    data=ingest.load_data(NPZ)
    print('validated',data['sha256'],dict(use),int(out['all_valid'].sum()),flush=True)
    write_json(ROOT/'全场解析.json',dict(sha256=data['sha256'],run_id=RUN,source_manifest_sha256=out['source_manifest_sha256'],
        capture_id=CAP,device=DEVICE,frames=dict(use),all_valid=int(out['all_valid'].sum()),age_limits_ms=p.shared['AGE_MS']))

def videos():
    index=gzip.open(A/'双路逐帧IMU索引.csv.gz','rt')
    with index:
        ids={(d['camera'],int(d['sequence'])):d for d in csv.DictReader(index)}
    check(len(ids)==10602,'unmatched frames')
    for cam in ['video0','video2']:
        folder=RAW/'同步影像'/cam
        last=0
        for chunk in sorted(folder.glob('[0-9]*.jsonl')):
            video=ar.regular(chunk.with_suffix('.mjpg'))
            rel=str(video.relative_to(RAW/'同步影像'))
            offset=0
            for line in ar.regular(chunk).read_text().splitlines():
                meta=json.loads(line)
                entry=ids.pop((cam,meta['sequence']))
                check(checked_frame(meta,entry,offset) and rel==entry['mjpg_file'] and meta['host_rx_unix_ns']>last,'inconsistent frame index')
                raw_ref=ar.regular(RAW/entry['raw_file'])
                check(raw_ref.is_relative_to(RAW) and raw_ref.name.endswith('.jsonl.gz'),'bad imu reference')
                last=meta['host_rx_unix_ns']
                event=dict(file=rel,frame=meta['sequence'],offset=offset,length=meta['length_bytes'],mono_ns=meta['host_rx_mono_ns'],
                           board_ns=str(meta['board_unix_ns']),imu_ns=entry['imu_board_ns'],imu_source=entry['source'],
                           pair_status=entry['status'],imu_minus_frame_ns=int(entry['imu_minus_frame_ns']),
                           raw_file=entry['raw_file'],line_1based=int(entry['line_1based']))
                offset+=event['length']
                yield cam,last,event
            check(video.stat().st_size==offset,'video truncated')
    check(not ids,'leftover frames')

def conn(role='p30_loader'):
    import psycopg
    return psycopg.connect(host=str(STORE/'run'),dbname='robodog',port=55438,user=role,connect_timeout=4)

def load_db():
    from psycopg.types.json import Jsonb
    identity()
    meta=json.loads(ar.regular(ROOT/'全场解析.json').read_text())
    check(ar.checksum(NPZ)==meta['sha256'] and meta['capture_id']==CAP,'invalid data file')
    check(ar.checksum(A/'原始文件.sha256')==meta['source_manifest_sha256'],'source changed')
    sha256_manifest(A,A/'整理文件.sha256')
    cams=list(videos())
    with conn() as c,c.transaction(),c.cursor() as cur:
        added=ingest.ingest(c,RUN,NPZ,device=DEVICE,kind='motion')
        if added:
            with cur.copy('COPY events(run_id,stream,ts_ns,ordinal,payload) FROM STDIN') as cp:
                for cam,ts,payload in cams:cp.write_row((RUN,cam,ts,0,Jsonb(payload)))
        cur.execute('SELECT stream,count(*) FROM events WHERE run_id=%s GROUP BY stream',(RUN,))
        check(dict(cur.fetchall())=={'video0':5301,'video2':5301},'wrong camera counts')
        for tab,n in [('joints',268062),('imu',107231)]:
            cur.execute(f'SELECT count(*) FROM {tab} WHERE run_id=%s',(RUN,))
            check(cur.fetchone()[0]==n,'inconsistent database contents')
    print(RUN,'inserted' if added else 'existing verified')

if __name__=='__main__':
    os.umask(0o077)
    {'prepare':make_npz,'load':load_db}[sys.argv[1]]()
