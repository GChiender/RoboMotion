"""Local-only view from the sealed optical sample, frame locators and motion scores."""
from pathlib import Path
import csv,hashlib,json,math,re,sys
from collections import defaultdict

NAMES=('原地左旋_001','原地右旋_001','D7','D8','D9','D10')
CAMS=('video0','video2')
CHOICES=((0,0),(4,0),(4,1))
SOURCES={'sight/正式/同帧.csv':'aa57378c6ff01971b1d965aa863829b227f32089d52dc6b04ede793dbd51e0da',
         'lens/正式/帧索引.csv':'0d7321c4a84d7135503c8b9f6c2787047e93d1370a90a5e6d54fb432ae876d14',
         '整段/双摄.csv':'981c8f11aaa72e4a82016022c302c4860c80d44422d1577959d1bdca96477d5a'}

def offset(ns,anchor):
    return (int(ns)-int(anchor))/1_000_000

def check(ok):
    if not ok:raise ValueError('missing or inconsistent optical evidence')

def val(x):
    q=float(x)
    check(math.isfinite(q))
    return q

def collect(samples,frames,metrics):
    frameset={}
    anchors={}
    current=defaultdict(list)
    scores={}
    for f in frames:
        k=f['clip'],f['camera'],int(f['seq'])
        check(k not in frameset and re.fullmatch('[0-9a-f]{64}',f['sha256']) and int(f['idx'])>=0 and int(f['segment'])>=0)
        check(anchors.setdefault(k[0],f['on_ns'])==f['on_ns'])
        frameset[k]=f
    for m in metrics:
        key=m['clip'],m['camera'],int(m['lag']),int(m['tau'])
        check(key not in scores and key[2:] in CHOICES)
        scores[key]=m
    used=set()
    for row in samples:
        name,cam=row['clip'],row['camera']
        start,end=int(row['start_seq']),int(row['end_seq'])
        check(end==start+1 and row['phase'] in ('start','cruise','stop'))
        refs=[]
        for seq,stamp in [(start,'begin_ns'),(end,'end_ns')]:
            k=(name,cam,seq)
            check(k in frameset)
            f=frameset[k]
            check(f['board_ns']==row[stamp] and f['event']==row['event'])
            used.add(k)
            refs.append([int(f['segment']),int(f['idx']),f['sha256']])
        a,b=[offset(row[q],anchors[name]) for q in ('begin_ns','end_ns')]
        check(a<b and 90<b-a<110)
        vec=lambda p:[val(row[p+'_'+ax]) for ax in 'xyz']
        current[name,cam].append(dict(i=end,a=a,b=b,t=(a+b)/2+11,phase=row['phase'],image=vec('image'),
            gyro=vec('gyro'),wait=val(row['dequeue_b']),refs=refs))
    check(used==set(frameset) and len(used)==977 and len(samples)==963 and len(current)==12 and len(scores)==36)
    out=[]
    for name in NAMES:
        for cam in CAMS:
            rows=current[name,cam]
            check(rows and all(x['i']<y['i'] and x['b']<=y['a'] for x,y in zip(rows,rows[1:])))
            arms=[]
            for d,t in CHOICES:
                key=name,cam,d,t
                check(key in scores and int(scores[key]['n'])==len(rows))
                terms=[val(scores[key][axis+'_rmse']) for axis in ('xyz','xy','z')]
                check(abs(3*terms[0]**2-2*terms[1]**2-terms[2]**2)<1e-10)
                arms.append(terms)
            out.append(dict(camera=cam,clip=name,rows=rows,metrics=arms))
    return out

def render(root:Path)->str:
    inputs=[]
    for name,digest in SOURCES.items():
        path=root/name
        check(hashlib.sha256(path.read_bytes()).hexdigest()==digest)
        with path.open(encoding='utf-8-sig') as q:inputs.append(list(csv.DictReader(q)))
    payload=json.dumps(collect(*inputs),ensure_ascii=False,separators=(',',':'),allow_nan=False)
    return Path(__file__).with_name('lens.html').read_text().replace('@@SERIES@@',payload.replace('<',r'\u003c'))

if __name__=='__main__':
    page=render(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x') as f:f.write(page)
    print('lens',hashlib.sha256(page.encode()).hexdigest())
