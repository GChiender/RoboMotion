"""Source and PNG checks for offline panel classification. No dispatch side effects."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import sqlite3
import struct,zlib
from contextlib import closing

from PIL import Image
from s2r_reentry.context import HERE
from s2r_jointloop import mission as sim
from . import panel

ROOT=Path(__file__).resolve().parents[3]
PINS={
    'patrol30/mission.py':'c4ecd5a9a4eac115ccb4b9999466869a2c19949bda7ca74e3527068e94bb948b',
    's2r_jointloop/mission.py':'3996a0041d7415406f65ba78a25283e26c0f5ab9f171faa7f7e1e3f4a48177f3',
    's2r_dispatch/mission.py':'084864aa8bbe2013854de835bdf0b2a81a1ede594836fc9556bbb8970f16f7d2',
    's2r_initial/panel.py':'dc5a94a6dca46d9c8355837c1888ec896d723f0698f78eb8dfeaa36bccbaccc4'}
CATALOG=HERE/'巡检.sqlite3'
PIN='c3a9005ea56583b1318ccc63d04fb6b02733b80a8c9d076d053d2ac5b6530311'


def need(ok,why):
    if not ok:raise ValueError(why)


def sha(f):
    h=sha256()
    with f.open('rb') as stream:
        for block in iter(lambda:stream.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def sources():
    need(sim.gc.classify is panel.original_vote and sim.gc.panel is panel.original,'actual baseline')
    for name,h in PINS.items():need(sha(Path(__file__).parent.parent/name)==h,name)
    need(sha(CATALOG)==PIN,'prior index')
    return dict(source=PINS,catalog=PIN)


def decode(blob):
    """Decode and drop file names, EXIF and all other telemetry before inspection."""
    if not isinstance(blob,bytes) or not 0<len(blob)<=2**20:return None
    if not blob.startswith(b'\x89PNG\r\n\x1a\n'):return None
    off=8
    while off+12<=len(blob):
        n=int.from_bytes(blob[off:off+4],'big')
        tag=blob[off+4:off+8]
        pos=off+8+n
        if pos+4>len(blob) or zlib.crc32(blob[off+4:pos])!=int.from_bytes(blob[pos:pos+4],'big'):return None
        off=pos+4
        if tag==b'IEND':
            if n or off!=len(blob):return None
            break
    else:return None
    try:
        with Image.open(BytesIO(blob),formats=('PNG',)) as img:
            if img.size!=(192,116) or img.mode!='RGB' or getattr(img,'n_frames',1)!=1:return None
            img.verify()
        with Image.open(BytesIO(blob),formats=('PNG',)) as img:
            return Image.frombytes('RGB',img.size,img.tobytes())
    except (OSError,ValueError,SyntaxError,Image.DecompressionBombError,struct.error,zlib.error):
        return None


def classify_png(blob):
    return panel.classify(decode(blob))


def predict(frame):
    a,b=panel.baseline(frame),panel.classify(frame)
    need(a in ('normal','alarm','unknown') and (b==a or (a,b)==('normal','unknown')),'promotion')
    return a,b


def history():
    out=[]
    with closing(sqlite3.connect(CATALOG.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.row_factory=sqlite3.Row
        query=("select site,batch,kind,path,log,panels from reentry_patrol where cohort='held' union all "
               "select site,batch,kind,path,log,panels from reentry_brakes where mode='long' order by site,batch,kind")
        jobs=list(db.execute(query))
        need(len(jobs)==136 and sum(j['panels'] for j in jobs)==390,'cohort')
        for j in jobs:
            path=Path(j['path']).relative_to('视觉/转向再入01')
            root=HERE if path.parts[0]=='留出' else HERE.parent
            p=(root/path).parent
            need(p.resolve()==p and p.is_relative_to(HERE.parent),'outside evidence')
            case=json.loads((p.parent/'case.json').read_text())
            log=p/'review.json'
            ledger=p.parent/'panel.jsonl'
            need(sha(log)==j['log']==case['decision'] and sha(ledger)==case['panel'],'journal')
            checks=json.loads(log.read_text())['checks']
            events=[json.loads(t) for t in ledger.read_text().splitlines()]
            shots=sorted(p.glob('station*.png'))
            need(len(shots)==len(checks)==j['panels'] and [sha(s) for s in shots]==case['lights'],'images')
            for f,row in zip(shots,checks,strict=True):
                need(f.resolve()==f and f.name=='station'+str(row['station'])+'.png','station')
                frame=decode(f.read_bytes())
                a,b=predict(frame)
                observed=[e for e in events if e.get('action')==row['action_id']]
                need(len(observed)==2 and [e['kind'] for e in observed]==['normal','consumed']
                    and observed[0]['step']==observed[1]['step'] and observed[0]['ms']==row['ms']
                    and 0<=observed[1]['ms']-row['ms']<=3000,'action')
                need(row['predicted']==row['expected']==a==case['fixture']=='normal','old classifications')
                seed=1000+int(j['site'][1:])*7+row['station']-1
                need(panel.original('normal',seed).tobytes()==frame.tobytes(),'fixture not reproduced')
                out.append(dict(site=j['site'],batch=j['batch'],kind=j['kind'],station=row['station'],
                    ms=row['ms'],consumed_ms=observed[1]['ms'],action=row['action_id'],
                    fixture=row['expected'],unapplied_label=row['baseline_light'],
                    baseline=a,candidate=b,path=str(Path(j['path']).with_name(f.name)),
                    png_sha=sha(f),rgb_sha=sha256(frame.tobytes()).hexdigest()))
    return out
