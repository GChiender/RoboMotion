"""Verify append-only video objects in RAM. No frame is written, displayed or exported."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import sys, os, json, re

if __package__:
    from .vault import ROOT,HERE,VERSION
else:
    from vault import ROOT,HERE,VERSION

WORK=HERE.parent/'media'
ANCHOR='0dbcb5df39236ce39991cb899ccb3718cf1768a51fcc9e6dc35e6fafbaeabe77'
PATTERN=re.compile(r'同步影像/(video[02])/([0-9]{7})[.](jsonl|mjpg)')


def check(test,label):
    if not test:raise ValueError(label)


def read_checked(path,expected=None):
    check(path.resolve()==path and path.is_file(),'unexpected source')
    st=lambda x:(x.st_dev,x.st_ino,x.st_size,x.st_mtime_ns,x.st_ctime_ns)
    before=st(path.stat())
    with os.fdopen(os.open(path,os.O_RDONLY|os.O_NOFOLLOW),'rb') as f:
        check(st(os.fstat(f.fileno()))==before,'file opened changed')
        data=f.read()
    check(st(path.stat())==before and len(data)==before[2],'changed during read')
    if expected is not None:
        check(sha256(data).hexdigest()==expected,'hash mismatch')
    return data


def bind(items):
    pairs={}
    for row in items:
        m=PATTERN.fullmatch(row['rel'])
        if not m:
            check(not row['category'].startswith('video'),'unexpected camera category')
            continue
        cam,index,suffix=m.groups()
        check(row['category']==cam+('_time' if suffix=='jsonl' else ''),'category mismatch')
        segment=pairs.setdefault((row['sid'],cam,int(index)),{})
        check(suffix not in segment,'duplicate member')
        segment[suffix]=row
    check(all(set(p)=={'mjpg','jsonl'} for p in pairs.values()),'missing sidecar')
    return sorted(pairs.items())


def bound():
    a=json.loads(read_checked(HERE/'本地原始锚点.json'))
    check(a['sha256']==ANCHOR and a['version']==VERSION and a['remote'] is False,'wrong local anchor')
    rows=json.loads(read_checked(ROOT/'manifest.json',ANCHOR))
    check(len(rows)==a['files'] and sum(r['bytes'] for r in rows)==a['bytes'],'stale scope')
    check(all(type(r['id'])==int and i==r['id'] for i,r in enumerate(rows)),'id mismatch')
    pairs=bind(rows)
    check(len(pairs)==477,'camera scope')
    return pairs


def read_object(row):
    data=read_checked(ROOT/'objects'/f"{row['id']:06d}",row['sha256'])
    check(len(data)==row['bytes'],'size mismatch')
    return data


def inspect_frame(data,offset,length):
    import cv2,numpy as np
    if offset<0 or length<0 or offset+length>len(data):return 'bounds',0,0
    if not length:return 'empty',0,0
    end=offset+length
    if length<4 or data[offset:offset+2]!=b'\xff\xd8' or data[end-2:end]!=b'\xff\xd9':
        return 'markers',0,0
    try:
        block=np.frombuffer(data,dtype='u1',offset=offset,count=length)
        thumb=cv2.imdecode(block,cv2.IMREAD_REDUCED_GRAYSCALE_8|cv2.IMREAD_IGNORE_ORIENTATION)
        if thumb is None or not thumb.size:return 'decode',0,0
        h,w=thumb.shape
        return 'ok',w,h
    except cv2.error:
        return 'decode',0,0


def inspect(pair):
    (sid,cam,idx),items=pair
    data=read_object(items['mjpg'])
    meta=read_object(items['jsonl'])
    stats=Counter()
    cursor=0
    dims=set()
    trouble=[]
    for line,raw in enumerate(meta.splitlines(),1):
        r=json.loads(raw)
        i,n=r['offset_bytes'],r['length_bytes']
        check(type(i)==int and type(n)==int,'index type')
        status,w,h=inspect_frame(data,i,n)
        stats[status]+=1
        if i!=cursor:stats['offset_error']+=1
        if bool(r['jpeg_markers'])!=(status in ('ok','decode')):stats['flag_disagree']+=1
        if status=='ok':dims.add((w,h))
        if status!='ok' or i!=cursor:trouble.append([line,status])
        cursor=i+n
    return dict(sid=sid,camera=cam,segment=idx,frames=len(meta.splitlines()),data_bytes=len(data),time_bytes=len(meta),
            tail_bytes=len(data)-cursor,shapes='|'.join(f'{w}x{h}' for w,h in sorted(dims)),
            **{k:stats[k] for k in ('ok','empty','markers','bounds','decode','offset_error','flag_disagree')},
            exceptions=trouble)


def run(part):
    check(part in (0,1),'bad partition')
    import cv2
    cv2.setNumThreads(1);cv2.ocl.setUseOpenCL(False)
    pairs=bound()[part::2]
    with (WORK/f'check{part}.jsonl').open('x',encoding='utf8') as f:
        for i,pair in enumerate(pairs,1):
            print(json.dumps(inspect(pair),sort_keys=True),file=f,flush=True)
            if i%25==0:print('parts checked',part,i,len(pairs),flush=True)
        print('complete',part,len(pairs),flush=True)

if __name__=='__main__':
    run(int(sys.argv[1]))
