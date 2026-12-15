"""Cross-domain offline readout. Never export an image, a box or an annotation note."""
from pathlib import Path
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor
from io import BytesIO
import csv,json,hashlib,gzip,sys
from PIL import Image
import PIL
from s2r_jointloop.sight import interpret
from s2r_rgb.fresh import SOURCE,LAB,V,CAMS,require,digest
from s2r_rgb.inputs import jsonl
from s2r_rgb.quick import OLD

LOCK='c56a18a4375a4536ec706878b3b53aaea71c5f1bb5d011b41b529f85bc08dbd6'
LABELS='0142aef1ada102ab6489a3aafd05078a501bf319ee56e09e9025df46859cadd8'
SPEC='5940e4ad76d64aa99f47af916cbc6abd0b32445de7c53b08a0338573a286bdbd'
OLD_SOURCE=LAB/'P30W_运动采集'/'步控_20261212T022002_376950376Z'

def freeze(folder):
    p=folder/'SHA256SUMS'
    require(digest(p)==LOCK,'source archive changed')
    manifest={line[66:]:line[:64] for line in p.read_text().splitlines()}
    for k in ('frames.jsonl','full.jsonl','gpu.jsonl','faults.csv'):
        require(digest(folder/k)==manifest[k],k)
    return manifest

def write(path,records):
    with path.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]))
        w.writeheader();w.writerows(records)

def put(path,obj):
    with path.open('x') as f:json.dump(obj,f,ensure_ascii=False,indent=2,allow_nan=False)

@lru_cache(12)
def idx(path):
    return jsonl(path)

def decode(task):
    group,cam,segment,num,seq,h=task
    require(group in ('C','D') and cam in CAMS,'source invalid')
    file=(SOURCE if group=='D' else OLD_SOURCE)/'同步影像'/cam/f'{segment:07d}.mjpg'
    record=idx(file.with_suffix('.jsonl'))[num]
    require(record['sequence']==seq and record['jpeg_markers'],'identity')
    with file.open('rb') as f:
        f.seek(record['offset_bytes']);buf=f.read(record['length_bytes'])
    require(len(buf)==record['length_bytes'] and hashlib.sha256(buf).hexdigest()==h,'frame corrupted')
    with Image.open(BytesIO(buf)) as image:
        require(image.size==(1280,720) and image.mode=='RGB','frame type')
        thumb=image.resize((96,54),Image.Resampling.BOX)
        near=image.resize((96,54),Image.Resampling.NEAREST)
        flag=interpret(thumb)
        red=sum(1 for r,g,b in thumb.get_flattened_data() if r>165 and g<94 and b<94)
        return dict(marker=flag,nearest=interpret(near),red=red)

def old():
    files={V/'predictions.jsonl.gz':OLD,V.parent/'eval/labels.jsonl':LABELS,V.parent/'protocol.json':SPEC}
    require(all(digest(k)==v for k,v in files.items()),'old source')
    labels=jsonl(V.parent/'eval/labels.jsonl')
    keys={(v['camera'],v['segment'],v['idx']):v for v in labels}
    result=[]
    with gzip.open(V/'predictions.jsonl.gz') as data:
        for line in data:
            row=json.loads(line);k=row['camera'],row['segment'],row['idx']
            gold=keys.pop(k,None)
            if gold is None:continue
            require(all(row[a]==gold[a] for a in ('sha256','sequence','boot_id')),'label id')
            v=row['V10']
            status=[r['status'] for r in v['occupancy']]
            result.append(dict(camera=k[0],segment=k[1],idx=k[2],seq=row['sequence'],sha256=row['sha256'],
                pair=gold['pair'],obstacle=int(gold['obstacle'] is True),occupied=int(gold['occupied'] is True),
                clear=int(gold['clear'] is True),occupied_unknown=int(gold['occupied'] is None),
                alarm=int(v['alarm']),near=status.count('near_in_lane'),uncertain=status.count('uncertain')))
    require(not keys and len(result)==96,'label coverage')
    return sorted(result,key=lambda z:(z['pair'],z['camera']))

def current(folder):
    frames=jsonl(folder/'frames.jsonl')
    rows=jsonl(folder/'full.jsonl')
    details=jsonl(folder/'gpu.jsonl')
    require(len(rows)==len(details)==5301 and len(frames)==10602,'full take only')
    result=[]
    for k,(r,d) in enumerate(zip(rows,details,strict=True)):
        require(d['seq']==r['batch']==r['seq']==k and r['ready_ns']==d['done'],'clock')
        for i,cam in enumerate(CAMS):
            y=frames[k*2+i];v=r['views'][i];g=d['views'][i]
            require(y['camera']==v['camera']==g['camera']==cam and y['seq']==k and
                    v['sha256']==y['sha256']==g['sha256'] and y['host_ns']==d['due'][i],'image identity')
            require(all(v[key]==g['full'][key] for key in ('alarm','near','uncertain')),'v10')
            result.append(dict(camera=cam,segment=y['segment'],idx=y['idx'],seq=k,sha256=y['sha256'],
                   region=r['region'],alarm=int(v['alarm']),near=v['near'],uncertain=v['uncertain'],
                   kind=g['full']['kind'],first=int(g['first']['alarm'])))
        require(r['alarm']==any(v['alarm'] for v in r['views']) and
                r['people_risk']==any(v['near'] or v['uncertain'] for v in r['views']),'alarm fusion')
    return result

def run(dest):
    src=dest.parent/'本台图像时序01'
    freeze(src)
    dest.mkdir()
    with ProcessPoolExecutor(max_workers=3) as pool:
        for group,data in [('C',old()),('D',current(src))]:
            jobs=[(group,*(v[k] for k in ('camera','segment','idx','seq','sha256'))) for v in data]
            for i,result in enumerate(pool.map(decode,jobs,chunksize=32)):
                data[i].update(result)
            write(dest/(group+'.csv'),data)
            print(group,len(data),sum(v['marker']!=0 for v in data),sum(v['alarm'] for v in data),flush=True)
    put(dest/'source.json',dict(python=sys.version.split()[0],pillow=PIL.__version__,D_manifest=LOCK,C_V10=OLD,
                                C_labels=LABELS,C_protocol=SPEC,C=digest(dest/'C.csv'),D=digest(dest/'D.csv')))
if __name__=='__main__':run(Path(sys.argv[1]))
