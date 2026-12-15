"""Read raw clocks and compare independent SQLite nearest-neighbour and causal anchors."""
from .clock_tools import *
import gzip,struct,sqlite3
from bisect import bisect_left
import numpy as np

TYPES={b'"latentos/imu"':'imu',b'"latentos/joint_state"':'state',b'"latentos/joint_command_mit"':'target'}
CAP={'imu':10000000,'state':4000000,'target':4000000}
def extract(s,old,db):
    spec=json.loads(signed(old,'timing.json').read_text())['hashes']
    samples={k:([],[],[],[]) for k in CAP}
    reader=db.execute('SELECT id,shard,line,send_ns,host_rx_mono_ns,ax,ay,az,wx,wy,wz,qx,qy,qz,qw FROM imu ORDER BY id')
    for idx in range(1,28):
        file='./raw/%06d.jsonl.gz'%idx
        p=s.parent/file
        need(digest(p)==spec[file],file)
        with gzip.open(p,'rb') as f:
            for line,b in enumerate(f,1):
                _,raw_rx,k,z=b.split(b',',3)
                if k not in TYPES:continue
                name=TYPES[k];rx=int(raw_rx)
                wire=bytes.fromhex(z[1:-3].decode())
                t=struct.unpack_from('<q',wire,17)[0]
                ts,h,sh,ln=samples[name]
                need(not ts or ts[-1]<t and h[-1]<=rx,'monotonic')
                ts.append(t);h.append(rx);sh.append(idx);ln.append(line)
                if name=='imu':
                    val=struct.unpack('<bq3dbq3dbq4d',wire[25:])
                    need(val[1]==val[6]==val[11]==t,'sensor disagreement')
                    need(next(reader)==(len(ts),p.name,line,t,rx,*val[2:5],*val[7:10],*val[12:]),'SQL raw mismatch')
    need(next(reader,None) is None,'imu rows')
    print({k:len(v[0]) for k,v in samples.items()},flush=True)
    return samples

def run():
    s,out,old=paths()
    file=s/'时间对齐/逐帧IMU.sqlite3'
    need(not file.with_name(file.name+'-wal').stat().st_size,'pending sqlite update')
    db=sqlite3.connect(file.resolve().as_uri()+'?mode=ro&immutable=1',uri=True)
    db.row_factory=None
    data=extract(s,old,db)
    times,hs,_,_=data['imu']
    diffs={k:np.asarray(v[1],dtype=np.int64)-v[0] for k,v in data.items()}
    raw={(r['camera'],int(r['seq'])):r for r in read(out/'原片.csv')}
    sql=db.execute('''select camera,sequence,mjpg_file,offset_bytes,length_bytes,board_unix_ns,host_rx_mono_ns,
        status,board_match_status,left_id,right_id,board_nearest_id FROM frame_imu_board ORDER BY sequence,camera''')
    result=[]
    for r,l in zip(lines(signed(old,'frames.jsonl')),sql,strict=True):
        c=r['camera'];n=r['seq'];orig=raw[c,n]
        t=r['board_ns'];rx=r['host_ns']
        need(l[:7]==(c,n,'%s/%07d.mjpg'%(c,r['segment']),int(orig['offset']),int(orig['length']),t,rx),'sql key')
        outrow=dict(camera=c,seq=n,status=l[7],review=l[8])
        candidates=[rx-r['dequeue_ns']];strict=True
        for k,(ts,h,sh,ln) in data.items():
            i=adjacent(ts,h,t,rx);a=bisect_left(ts,t-2000000000)
            need(i>=max(a,1),'anchor')
            anchor=t+int(diffs[k][a:i+1].min())
            candidates.append(anchor)
            pt=r['refs'][k]
            dt=t-ts[i];dh=h[i]-h[i-1];gap=ts[i]-ts[i-1]
            need((anchor,ts[i],h[i],sh[i],ln[i],dt,dh,gap)==(r['anchors'][k],pt['stamp_ns'],pt['host_ns'],
               pt['chunk'],pt['line'],pt['age_ns'],pt['previous_host_gap_ns'],pt['previous_board_gap_ns']),'prior reference')
            strict&=dt<=CAP[k] and dh<=20000000 and gap<=CAP[k]
            outrow.update({k+'_chunk':sh[i],k+'_line':ln[i],k+'_age':dt,k+'_prev_hgap':dh,k+'_prev_bgap':gap,
                           k+'_anchor':anchor})
        need(strict==r['strict'] and min(candidates)==r['stamp_ns'],'old strict')
        a=bisect_right(times,t)-1;b=bisect_left(times,t);j=nearest(times,t)
        need((a+1,b+1 if b<len(times) else None,j+1 if j>=0 else None)==l[9:],'bracket')
        outrow.update(stamp_ns=min(candidates),anchor_spread=max(candidates[1:])-min(candidates),strict=int(strict),
                      left=a+1,right=l[10],near=l[11],near_offset=times[j]-t if j>=0 else None,
                      right_board=times[b]-t if j>=0 else None,right_host_lead=rx-hs[b] if j>=0 else None,
                      bracket_bgap=times[b]-times[a] if j>=0 else None,bracket_hgap=hs[b]-hs[a] if j>=0 else None)
        result.append(outrow)
    write(out/'逐帧时钟.csv',result)
    print('indexed',len(result),'nearest future',sum((r['near_offset'] or 0)>0 for r in result),
          'min available lead',min(r['right_host_lead'] for r in result if r['right_host_lead'] is not None))

if __name__=='__main__':run()
