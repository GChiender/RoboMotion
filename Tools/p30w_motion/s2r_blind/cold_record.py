"""Target-only validation of delivered portable databases and real camera-to-IMU links."""
from contextlib import closing
from collections import Counter,defaultdict
from io import BytesIO
from pathlib import Path
import csv, json, gzip, sqlite3, struct
from .cold_restore import check, hashed, emit, RUN, CAP, path_key

# Fixed table definitions for v1 portable patrol exports, never SQL from the archive.
INDEX_TABLES = {
    'environments': 'scene TEXT PRIMARY KEY,name TEXT,family TEXT,geometry TEXT,xml TEXT',
    'runs': ('id TEXT PRIMARY KEY,scene TEXT REFERENCES environments,model TEXT,condition TEXT,'
             'met_expectation INTEGER,returned INTEGER,reason TEXT,seconds REAL,receipts INTEGER,'
             'plan INTEGER,position_m REAL,heading_deg REAL,trace TEXT'),
    'inspections': ('id TEXT REFERENCES runs,station INTEGER,seconds REAL,classification TEXT,path TEXT,'
                    'PRIMARY KEY(id,station)'),
}
EVENT_TABLES = {
    'sessions': 'mission TEXT PRIMARY KEY,digest TEXT,state TEXT,open INTEGER',
    'events': 'mission TEXT,event TEXT,digest TEXT,answer TEXT,PRIMARY KEY(mission,event)',
}


def export_db(db, index):
    check(db.execute('PRAGMA integrity_check').fetchall() == [('ok',)] and
          not db.execute('PRAGMA foreign_key_check').fetchall(), 'corrupt database')
    tables = INDEX_TABLES if index else EVENT_TABLES
    check({x for x, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")} == set(tables),
          'unexpected tables')
    return {t: [list(r) for r in db.execute(f'SELECT * FROM {t} ORDER BY rowid')] for t in tables}


def sqlite(root,base,objects):
    tables=Counter()
    totals=[]
    for row in objects:
        file=base/path_key(row['source'])
        index=row['source']=='巡检索引.sqlite3'
        schema=INDEX_TABLES if index else EVENT_TABLES
        data=json.loads((root/path_key(row['object'])).read_text())
        check(data.keys()==schema.keys(),'schema mismatch')
        file.parent.mkdir(parents=True,exist_ok=True)
        with file.open('xb'):
            pass
        with closing(sqlite3.connect(file)) as db,db:
            db.execute('PRAGMA foreign_keys=ON')
            for name,columns in schema.items():
                db.execute(f'CREATE TABLE {name} ({columns})')
                n=len(db.execute(f'PRAGMA table_info({name})').fetchall())
                db.executemany(f'INSERT INTO {name} VALUES ({",".join(["?"]*n)})',data[name])
                tables[name]+=len(data[name])
            if index:
                db.execute("CREATE VIEW review AS SELECT id,station,seconds,classification,path FROM inspections WHERE classification != 'normal'")
                refs=[p for rec in data['environments'] for p in rec[-2:]]
                refs.extend(rec[-1] for t in ('runs','inspections') for rec in data[t])
                check(len(refs)==1196 and len(set(refs))==1196 and
                      all((base/path_key(p)).is_file() for p in refs),'reference')
                check(db.execute('select count(*) from review').fetchone()==(210,),'review')
        with closing(sqlite3.connect(file.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)) as saved:
            check(export_db(saved,index)==data,'reconstructed db changed')
        totals.append(dict(file=row['source'],logical_rows=sum(len(v) for v in data.values()),
                           logical_equal=1,byte_equal=int(hashed(file)==row['sha256']),
                           refs=1196 if index else 0))
    check(len(totals)==31 and sum(r['refs'] for r in totals)==1196,'patrol coverage')
    emit(base.parent/'巡检库.csv',totals)
    print('SQLite',dict(tables),flush=True)

def frames(record):
    from PIL import Image
    out=[]
    rows=defaultdict(dict)
    with (record/'索引/双路逐帧IMU索引.csv').open(encoding='utf-8-sig') as f:
        for row in csv.DictReader(f):
            name=path_key(row['mjpg_file'])
            offset=int(row['offset_bytes'])
            check(offset not in rows[name],'duplicate camera offset')
            rows[name][offset]=row
    targets=defaultdict(lambda:defaultdict(list))
    camera_root=record/'原始/同步影像'
    for file in sorted(camera_root.glob('video*/*.mjpg')):
        rel=file.relative_to(camera_root).as_posix()
        index=rows.pop(rel)
        counts=Counter()
        maxima=0
        with file.open('rb') as f, file.with_suffix('.jsonl').open() as g:
            for line in g:
                side=json.loads(line)
                row=index.pop(f.tell())
                check(row['camera']==file.parent.name and all(int(row[k])==side[k] for k in
                      ('epoch','sequence','offset_bytes','length_bytes','board_unix_ns')), 'camera index mismatch')
                jpeg=f.read(int(row['length_bytes']))
                check(jpeg[:2]==b'\xff\xd8' and jpeg[-2:]==b'\xff\xd9','broken JPEG')
                with Image.open(BytesIO(jpeg)) as img:
                    img.load()
                    width,height=img.size
                targets[path_key(row['raw_file'])][int(row['line_1based'])].append(row)
                err=int(row['imu_board_ns'])-int(row['board_unix_ns'])
                check(err==int(row['imu_minus_frame_ns']),'wrong match offset')
                maxima=max(maxima,abs(err))
                counts['frames']+=1
                counts[row['source']]+=1
                counts[row['status']]+=1
            check(not f.read(1) and not index,'unindexed bytes')
        out.append(dict(camera=file.parent.name,segment=file.stem,width=width,height=height,
                        frames=counts['frames'],parent=counts['parent'],directed=counts['directed'],
                        flagged=counts['matched_host_jitter'],max_abs_match_ns=maxima))
        print('decoded',rel,counts['frames'],flush=True)
    check(not rows and sum(r['frames'] for r in out)==10602,'camera total mismatch')
    verified=0
    for name,refs in targets.items():
        with gzip.open(record/'原始'/name,'rb') as source:
            for i,line in enumerate(source,1):
                if i not in refs:
                    continue
                packet=json.loads(line)
                check(packet[2]=='latentos/imu','wrong topic')
                wire=bytes.fromhex(packet[3])
                check(wire.startswith(b'LOCD'),'wrong message')
                timestamp=struct.unpack_from('<Q',wire,17)[0]
                for ref in refs.pop(i):
                    check(timestamp==int(ref['imu_board_ns']),'IMU timestamp mismatch')
                    verified+=1
                if not refs:
                    break
        check(not refs,'unresolved raw IMU')
    check(verified==10602,'missing frame')
    emit(record.parent/'逐帧.csv',out)
    print('relinked',verified,flush=True)

def telemetry(record):
    import numpy as np
    root=record/'索引'
    data=json.loads((root/'全场解析.json').read_text())
    check(data['capture_id']==CAP and data['run_id']==RUN and data['sha256']==hashed(root/'全场母源.npz'),'wrong recording')
    stats=[]
    with np.load(root/'全场母源.npz',allow_pickle=False) as npz:
        for key in npz.files:
            npz[key]  # trigger full CRC and shape validation
        for topic,field,shape in [
            ('latentos/joint_state','q',(268062,16)),
            ('latentos/imu','raw_imu',(107231,10)),
            ('latentos/joint_command_mit','raw_target',(268072,16,7)),
            ('latentos/mc/se2_velocity_command','raw_cmd',(16795,3))]:
            check(npz[field].shape==shape and data['frames'][topic]==shape[0],'wrong telemetry')
            stats.append(dict(topic=topic,field=field,rows=shape[0],channels=shape[1],width=shape[2] if len(shape)>2 else 1))
    with np.load(root/'接收边沿.npz',allow_pickle=False) as npz:
        edges=npz['edges']
        check(edges.shape==(457691,) and edges.dtype.itemsize==49,'bad edges')
        stats.append(dict(topic='edge_log',field='edges',rows=len(edges),channels=len(edges.dtype.names),width=1))
    emit(record.parent/'遥测.csv',stats)
    print('telemetry',len(stats),flush=True)

if __name__=='__main__':
    import sys
    root=Path(sys.argv[1])/'备份'
    telemetry(root)
    frames(root)
