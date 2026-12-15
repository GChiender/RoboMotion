"""Source diagnostics for 30 Hz single-view B and simultaneous 10 Hz D. Offline only."""
from pathlib import Path
from io import BytesIO
from tempfile import TemporaryDirectory
from PIL import Image
import numpy as np
import csv,json,sys
from .source import check,rate,lower,mjpeg_modes,next_offsets,paired,payload
from s2r_camloop.boot_source import cameras,RAW,SETS,read
from s2r_pairpath.link_source import camera
from s2r_pairpath.link import join

PINS={
 'video2/0000001.mjpg':'55c0a269f2342105b9148a7b670642824437ad9e2fec1ccc615258f0f63923e5',
 'video2/0000001.jsonl':'aa20692741f73e347e413519e1a3a181d2cf65eba209f00f64f38028b64cfdaa',
 'video2/events.jsonl':'a11c87af13004e4e095b97950e32d5aa7152f1122a31742f02aa771da64d8f83',
 'video0/events.jsonl':'356e00893641a60e9b0dfcfc675f086c67775a34adce6a6b53ae76fb6e1a4e6c',
 'video0/ssh.log':'c5fd945801786297e4e296799e230768b28c0a213a7da03c5c2db5375eb3baab'}
FORMATS='5459cead15c2d40151836ca2cdc5f80c100e56befbfa411be20411a458187f3b'
FORMAT_PATH=RAW.parent/'P30W_can3_相机_20261210T055907Z/camera-formats.txt'
M=1_000_000
def save(out,name,rows):
    with (out/(name+'.csv')).open('x',encoding='utf-8-sig',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

def modes():
    choices=mjpeg_modes(read(FORMAT_PATH,pin=FORMATS).decode())
    selected=[dict(camera=cam,width=w,height=h,hz=x) for cam,w,h,rates in choices
              if (w,h) in ((640,480),(1280,720)) for x in rates]
    check(len(selected)==32 and {a['camera'] for a in selected}=={'video2','video0'},'format list')
    for cam in ('video2','video0'):
        for size in (640,1280):
            check([a['hz'] for a in selected if a['width']==size and a['camera']==cam]
                  ==[90,60,30,20,15,10,7.5,5],'enumerated rates')
    return selected

def summary(batch,cam,epoch,fps,arr):
    cut=arr[arr[:,0]>=7]
    n,t,q=cut[:,:3].T
    delta=q-t
    adjacent=np.array(next_offsets(n,t,q))
    return dict(batch=batch,camera=cam,epoch=epoch,hz=fps,total=len(arr),rows=len(n),
          first=int(n[0]),last=int(n[-1]),median_ns=float(np.median(delta)),min_ns=int(min(delta)),
          max_ns=int(max(delta)),adjacent=len(adjacent),median_vs_next_ns=float(np.median(adjacent)),
          abs_within_ms=int(np.sum(abs(adjacent)<=M)),before_next=int(np.sum(adjacent<0)))

def b_source():
    streams=cameras('B')
    folder=RAW/SETS['B'][0]/'同步影像'
    blobs={k:read(folder/k,pin=v) for k,v in PINS.items()}
    status=[]
    for cam in ['video2','video0']:
        fmt=[a for a in map(json.loads,blobs[cam+'/events.jsonl'].splitlines()) if a['event']=='format']
        for a in fmt:
            n=len(streams[(cam,a['epoch'])]['frames'])
            status.append(dict(camera=cam,epoch=a['epoch'],width=a['width'],height=a['height'],
                           hz=a['fps_num'],frames=n))
    empty=[r for r in status if not r['frames']]
    check(len(status)==30 and len(empty)==27 and all(r['camera']=='video0' and r['hz']==30 for r in empty),'missing views')
    errors=blobs['video0/ssh.log'].count(b'OSError: [Errno 28]')
    check(errors==27,'diagnostic log')
    rows=[json.loads(x) for x in blobs['video2/0000001.jsonl'].splitlines()]
    raw=blobs['video2/0000001.mjpg']
    front=streams['video2',1]
    check(len(rows)==len(front['frames'])==864 and front['hz']==30,'B high-rate')
    counts=0
    for i,row in enumerate(rows):
        check(paired((row['boot_id'],row['epoch'],row['sequence']),(front['boot'],1,i+1))
              and row['v4l2_flags']==73729 and row['jpeg_markers'],'B frame tag')
        piece=payload(raw,counts,row['offset_bytes'],row['length_bytes'])
        counts+=len(piece)
        check(piece.startswith(b'\xff\xd8') and piece.endswith(b'\xff\xd9'),'jpeg boundaries')
        with Image.open(BytesIO(piece)) as im:
            check(im.size==(640,480) and im.format=='JPEG','B dimensions')
            im.load()
    check(counts==len(raw),'archive bytes')
    stats=[summary('B',k,j,x['hz'],x['frames']) for (k,j),x in streams.items() if len(x['frames'])]
    check([(r['camera'],r['epoch'],r['hz'],r['total']) for r in stats]==[
           ('video2',1,30,864),('video2',2,10,1374),('video0',28,10,1366)],'B coverage')
    for item in stats:
        stream_rows=[json.loads(line) for part in sorted((folder/item['camera']).glob('[0-9]*.jsonl'))
              for line in part.read_text().splitlines()]
        col=[(r['v4l2_mono_ns'],r['length_bytes']) for r in stream_rows if r['epoch']==item['epoch'] and r['sequence']>=7]
        check(len(col)==item['rows'],'rate count')
        item['actual_hz'],item['payload_mbps']=rate(*zip(*col))
    return status,stats,dict(decoded=len(rows),bytes=counts,empty=len(empty),errors=errors)

def d_source():
    ((epoch,boot),groups),=camera('D').items()
    x=np.stack(groups,axis=1)
    check(epoch==1 and x.shape==(5301,2,8) and np.all(x[:,:,0]==np.arange(5301)[:,None]),'D continuity')
    stats=[summary('D',name,1,10,arr) for name,arr in zip(('video2','video0'),groups)]
    for item,arr in zip(stats,groups):
        item['actual_hz'],item['payload_mbps']=rate(arr[7:,1].tolist(),arr[7:,5].tolist())
    v,q,h=(x[7:,:,j] for j in [1,2,3])
    check(np.all((v[:,1]>v[:,0])&(v[:,1]-v[:,0]<40*M)),'D ordering')
    by=join(v,q,h,10_000)
    records=[]
    for j in range(1,len(v)):
        prev=int(v[j-1,0])
        bound=lower(prev,q[j].tolist(),h[j].tolist(),10_000)
        check(bound==max(q[j])-prev+by['floor'][j],'independent reconstruction')
        margin=int(x[j+6,:,7].max())
        records.append(dict(sequence=j+7,previous_front=prev,front=v[j,0],rear=v[j,1],
            front_dequeue=q[j,0],rear_dequeue=q[j,1],front_rx=h[j,0],rear_rx=h[j,1],
            board_span_ns=max(q[j])-prev,lower_ns=bound,prior_margin_ns=margin,
            excess_ns=bound+margin-250*M,expired=int(bound+margin>250*M)))
    missed=[a for a in records if a['expired']]
    check(len(missed)==1 and missed[0]['sequence']==2775 and missed[0]['excess_ns']==3426338,'bound')
    metrics=dict(pairs=len(v),transitions=len(records),minimum=int(min(by['board'])),
        median=float(np.median(by['board'])),maximum=int(max(by['board'])),
        median_skew=float(np.median(v[:,1]-v[:,0])),max_board_span=max(int(z['board_span_ns']) for z in records),
        violating=missed[0]['sequence'],excess=int(missed[0]['excess_ns']),boot=boot)
    return stats,records,metrics

def run(out):
    fmt=modes()
    status,b,bmeta=b_source()
    d,records,dmeta=d_source()
    out.mkdir()
    save(out,'能力声明',fmt)
    save(out,'开流',status)
    save(out,'分路',b+d)
    save(out,'相邻下界',records)
    meta=dict(b=bmeta,d=dmeta,formats=str(FORMAT_PATH),formats_sha256=FORMATS,b_files=PINS,
       inputs={k:dict(folder=str(RAW/SETS[k][0]/'同步影像'),stream_sha256=SETS[k][1]) for k in ('B','D')})
    (out/'来源.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False)+'\n')
    from .source_note import render
    (out/'报告.md').write_text(render(b+d,meta))

if __name__=='__main__':
    if sys.argv[1]=='--verify':
        dest=Path(sys.argv[2])
        with TemporaryDirectory() as d:
            out=Path(d)/'run'
            run(out)
            check({f.name:f.read_bytes() for f in dest.iterdir()}==
                  {f.name:f.read_bytes() for f in out.iterdir()},'different evidence')
    else:run(Path(sys.argv[1]))
