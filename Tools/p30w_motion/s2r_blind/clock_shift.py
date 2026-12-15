"""Audit apparent camera rates against primary board/host/IMU records."""
from collections import defaultdict
import csv,gzip,json,sys
from pathlib import Path
from .clock_probe import N,old,digest,require,save,MS
from s2r_rgb import fresh
from s2r_transfer import sessions
MANIFEST='aa0ff3af66ee93fd07a69cd19cb79a4255336306ae1c8a901964a8a641f9211c'

def read(path):
    with path.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))

def primary(frames):
    mf=fresh.RAW/'原始文件.sha256'
    require(digest(mf)==MANIFEST,'raw manifest')
    offsets={s[66:]:s[:64] for s in mf.read_text().splitlines()}
    paths={}
    def checked(name):
        p=fresh.SOURCE/name
        paths[name]=digest(p)
        require(paths[name]==offsets['./'+name],name)
        return p
    require(digest(fresh.SOURCE/'session.json')==sessions.SOURCES['D'][2][0] and
            sessions.match('D27',fresh.read(fresh.SOURCE/'session.json')),'device')
    packets=defaultdict(dict)
    for x in frames:
        for kind,ref in x['refs'].items():
            val=(kind,ref['stamp_ns'],ref['host_ns'])
            seen=packets[ref['chunk']].setdefault(ref['line'],val)
            require(seen==val,'inconsistent source')
    found=0
    for k,target in sorted(packets.items()):
        with gzip.open(checked(f'raw/{k:06d}.jsonl.gz')) as f:
            for line,raw in enumerate(f,1):
                if line not in target:continue
                _,rx,topic,hexdata=json.loads(raw)
                kind=sessions.TOPICS[topic]
                ts,_=sessions.decode(kind,bytes.fromhex(hexdata))
                require(target[line]==(kind,ts,rx),'reference')
                found+=1
    require(found==sum(map(len,packets.values())),'missing record')
    boot=set()
    for j,cam in enumerate(('video0','video2')):
        seq=0
        for part in range(1,10):
            with checked(f'同步影像/{cam}/{part:07d}.jsonl').open() as f:
                for idx,line in enumerate(f):
                    a=json.loads(line)
                    b=frames[2*seq+j]
                    v=a['v4l2_mono_ns']
                    boot.add(a['boot_id'])
                    require((cam,part,idx,a['sequence'],v,a['host_rx_mono_ns'],a['board_unix_ns'],
                             a['board_dequeue_mono_ns']-v,a['clock_uncertainty_ns'])==
                            tuple(b[k]for k in ('camera','segment','idx','seq','v4l2_ns','host_ns','board_ns',
                                  'dequeue_ns','uncertainty_ns')),'original timing')
                    b['host_wall_ns']=a['host_rx_unix_ns']
                    seq+=1
        require(seq==5301,'pair coverage')
    require(len(boot)==1,'reboot')
    return dict(manifest=MANIFEST,files=paths,distinct_packets=found,refs=3*len(frames),original_meta=len(frames))

def elapsed(a,b):
    def diff(k):return b[k]-a[k]
    v=diff('v4l2_ns')
    x=dict(v4l2_ns=v,board_ns=diff('board_ns'),dq_board_ns=v+diff('dequeue_ns'),host_rx_ns=diff('host_ns'),
           host_wall_ns=diff('host_wall_ns') if 'host_wall_ns' in b else None,
           mapped_ns=diff('stamp_ns'),change_ns=diff('stamp_ns')-v)
    for k in ('imu','state','target'):
        first=a['refs'][k];last=b['refs'][k]
        x[k+'_board_ns']=last['stamp_ns']-first['stamp_ns']
        x[k+'_rx_ns']=last['host_ns']-first['host_ns']
    return x

def stratify(items):
    out=[]
    for field in ('rx','dq'):
        for bound in [1,4,10,20,None]:
            sub=[r for r in items if r['source']==field and (bound is None or r['change_abs_ns']<=bound*MS)]
            out.append(dict(source=field,limit_ms=bound,count=len(sub),
                any_phase_max_ns=max(int(x['best_ns'])for x in sub),
                all_phases_max_ns=max(int(x['worst_ns'])for x in sub),
                **{name+str(t):sum(int(v[k])>=t*MS for v in sub)for name,k in
                [('all_at_','worst_ns'),('any_at_','best_ns')]for t in (0,5,10,15,20,25,30,40)}))
    return out

def run(root):
    meta=[];maxima={}
    for session in 'CD':
        r,f,_,_=old.load(session)
        if session=='D':
            raw=primary(f)
            print('raw',raw['distinct_packets'],raw['refs'],flush=True)
            with (root/'原始核对.json').open('x') as out:json.dump(raw,out,ensure_ascii=False,indent=2)
        for i in range(len(r)-N+1):
            first=r[i].get('source_seq',i)
            for j in range(2):
                a,b=f[2*i+j],f[2*(i+N-1)+j]
                z=elapsed(a,b)
                maxima[session,first]=max(maxima.get((session,first),0),abs(z['change_ns']))
                meta.append(dict(session=session,camera=a['camera'],start_seq=first,last_seq=first+N-1,**z))
    save(root/'窗口钟差.csv',meta)
    cases=read(root/'容限.csv')
    for row in cases:row['change_abs_ns']=maxima[row['session'],int(row['start_seq'])]
    table=stratify(cases)
    save(root/'分层.csv',table)
    print('budget',[(r['source'],r['limit_ms'],r['count'],r['all_phases_max_ns'])for r in table],flush=True)
if __name__=='__main__':run(Path(sys.argv[1]))
