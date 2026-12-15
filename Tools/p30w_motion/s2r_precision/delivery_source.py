"""Recover arrivals directly from both signed message histories. No reconciliation by interpolation."""
import sys,gzip,hashlib,struct,json
from s2r_async.clock_tools import need,dump,write,digest
from s2r_async.clock_wire import TYPES
from s2r_rgb.fresh import SOURCE as source, RAW, MANIFEST
from .delivery import CAP,combine,MS
import numpy as np
from pathlib import Path

def load():
    p=RAW/'原始文件.sha256'
    need(digest(p)==MANIFEST,'capture version')
    spec={n:v for v,n in [s.split('  ',1) for s in p.read_text().splitlines()]}
    def verified(path):
        need(spec['./'+str(path)]==digest(source/path),str(path))
        return source/path
    folder=Path('定向遥测实录')
    child=json.loads(verified(folder/'session.json').read_text())
    parent=json.loads(verified(Path('session.json')).read_text())
    need(child['parent_capture_id']==parent['capture_id'],'parent')
    topic=[TYPES[('"'+k+'"').encode()] for k in child['topic_order']]
    need(child['edge_struct']=='<BQQQQQQ','edge')
    edges=struct.Struct('<BQQQQQQ').iter_unpack(verified(folder/'接收边沿.bin').read_bytes())
    def scan(side,limit):
        result={k:[] for k in CAP};last={}
        for shard in range(1,limit+1):
            shard_path=Path(f'raw/{shard:06d}.jsonl.gz')
            with gzip.open(verified(folder/shard_path if side else shard_path)) as f:
                for line,r in enumerate(f,1):
                    _,h,k,packet=r.split(b',',3)
                    if not side and k not in TYPES:continue
                    b=bytes.fromhex(packet[1:-3].decode())
                    t=struct.unpack_from('<q',b,17)[0]
                    stream=TYPES[k];host=int(h)
                    if side:
                        idx,seq,w,callback,_,_,rx=next(edges)
                        need(topic[idx]==stream and w==t and rx==host,'edge mismatch')
                        if stream in last:need(seq==last[stream]+1,'packet lost')
                        last[stream]=seq
                    vals=result[stream]
                    need(not vals or (t>vals[-1][0] and host>vals[-1][1]),'arrival order')
                    vals.append((t,host,hashlib.sha256(b).digest(),side,shard,line))
        return result
    a,b=scan(0,27),scan(1,77)
    need(next(edges,None) is None,'edges left')
    return a,b

def build(out):
    a,b=load()
    summary=[];arrays={}
    cols=['board','host','side','chunk','line']
    for k in CAP:
        merged,dedup,late=combine(a[k],b[k])
        for method,vals in [('parent',a[k]),('direct',b[k]),('first',merged)]:
            print(method,k,len(vals),dedup,late,flush=True)
            arr=np.array([(x,y,*other) for x,y,_,*other in vals],dtype='<i8')
            arrays[f'{method}_{k}']=arr
            summary.append(dict(path=method,stream=k,packets=len(vals),direct=int(arr[:,2].sum()),
                duplicates=dedup if method=='first' else 0,late=late if method=='first' else 0,
                board_gaps=int(np.sum(np.diff(arr[:,0])>CAP[k])),
                host_gaps=int(np.sum(np.diff(arr[:,1])>20*MS)),first_ns=int(arr[0,1]),last_ns=int(arr[-1,1])))
    out.mkdir(exist_ok=False)
    np.savez_compressed(out/'arrivals.npz',**arrays)
    dump(out/'source.json',dict(manifest=MANIFEST,columns=cols,source=digest(Path(__file__)),
         logic=digest(Path(__file__).with_name('delivery.py')),arrivals=digest(out/'arrivals.npz')))
    write(out/'收包.csv',summary)

if __name__=='__main__': build(Path(sys.argv[1]))
