"""Offline comparison of parent and secondary IMU against one actual SE2 board clock."""
from pathlib import Path
import sys, json, gzip
import numpy as np
import yaw
from auto_action_edges import EDGE, FIELDS, TOPICS, BOARD_LIMIT_NS, HOST_LIMIT_NS
from auto_turn_tail import _check_capture_events, _Unavailable

DTYPE=np.dtype(list(zip(FIELDS,['u1']+['<u8']*6)))
IMU,SE2,MS=yaw.IMU,yaw.SE2,yaw.MS
if DTYPE.itemsize!=EDGE.size:
    raise ValueError('edge format')

def pair(t,h,b,t2,h2,b2):
    common,ix,iy=np.intersect1d(t,t2,assume_unique=True,return_indices=True)
    different=common[b[ix]!=b2[iy]]
    delta=(h[ix]-h2[iy])/MS
    return dict(same_board_ns=len(ix),parent_samples=len(t),direct_samples=len(t2),
                different_payload=len(different),disagree_ns=different[:10].tolist(),
                parent_minus_direct_median_ms=float(np.median(delta)) if len(ix) else None,
                parent_minus_direct_min_ms=float(np.min(delta)) if len(ix) else None,
                parent_minus_direct_max_ms=float(np.max(delta)) if len(ix) else None)

def edge_issues(data,k):
    seq=data['sequence'].astype('i8')
    board=data['board_send_realtime_ns'].astype('i8')
    host=data['host_receive_monotonic_ns'].astype('i8')
    dq,db,dh=np.diff(seq),np.diff(board),np.diff(host)
    bad=(dq!=1)|(db>BOARD_LIMIT_NS[k])|(db<=0)|(dh>HOST_LIMIT_NS)|(dh<0)
    return [dict(board_ns=int(board[j+1]),seq=int(seq[j+1]),host_ns=int(host[j+1]),
            sequence_step=int(dq[j]),board_ms=float(db[j]/MS),host_ms=float(dh[j]/MS))
            for j in np.flatnonzero(bad)]

def edges(d,mi,h,t,window=None):
    p=d/'接收边沿.bin'
    if p.stat().st_size%EDGE.size or (mi.get('edge_struct'),mi.get('edge_fields'),mi.get('topic_order'))!=(
        EDGE.format,list(FIELDS),list(TOPICS)): raise ValueError('unrecognized directed sequence journal')
    data=np.memmap(p,mode='r',dtype=DTYPE)
    if window is not None:
        lo,hi=np.searchsorted(data['host_receive_monotonic_ns'],window)
        data=data[lo:hi]
    if np.any(data['topic_index']>2) or np.any(data['host_receive_monotonic_ns'][1:]<
                                             data['host_receive_monotonic_ns'][:-1]):
        raise ValueError('invalid edge order')
    output={}
    for k,name in enumerate(TOPICS):
        sub=data[data['topic_index']==k]
        if k==0 and not (np.array_equal(sub['host_receive_monotonic_ns'],h) and
                         np.array_equal(sub['board_send_realtime_ns'],t)):
            raise ValueError('IMU sequence journal differs from directed raw')
        output[name]=dict(count=len(sub),issues=edge_issues(sub,k),
                          first_board_ns=int(sub['board_send_realtime_ns'][0]) if len(sub) else None,
                          last_board_ns=int(sub['board_send_realtime_ns'][-1]) if len(sub) else None)
    return output

def get(base,topics,window):
    if window:
        for name in topics:
            for h,w in yaw._shard_rows(base,name,window[0],window[1]-1,[]):
                yield h,name,w
        return
    for file in sorted((base/'raw').glob('*.jsonl.gz')):
        with gzip.open(file,'rb') as lines:
            for line in lines:
                if b'"latentos/imu"' in line or b'"latentos/mc/se2_velocity_command"' in line:
                    _,h,topic,w=json.loads(line)
                    if topic in topics:
                        yield h,topic,bytes.fromhex(w)

def load(base,window,directed=False):
    sys.path.insert(0,str(yaw.CODEC))
    codec=yaw._motion_codec()
    imu,arb,raw=[],[],[]
    for h,topic,w in get(base,(IMU,) if directed else (IMU,SE2),window):
        if topic==IMU:
            if len(w)!=132: raise ValueError('invalid IMU size')
            imu.append((h,*yaw.decode_imu_heading(w)))
            raw.append(w)
        else:
            msg=codec.decode(w)
            if len(w)!=49 or msg.schema_version!=codec.SCHEMA_VERSION or msg.send_time_ns<=0:
                raise ValueError('bad arbitration packet')
            arb.append((h,msg.send_time_ns,msg.x,msg.y,msg.yaw))
    if not imu or (not directed and not arb): raise ValueError('missing stream')
    return tuple(map(np.array,zip(*imu))),np.array(raw,dtype='V132'),tuple(map(np.array,zip(*arb)))

def frozen(t,b):
    wires=b.view(np.uint8).reshape((-1,132))
    change=np.flatnonzero(np.any(np.diff(wires[:,34:58],axis=0),axis=1)|
                           np.any(np.diff(wires[:,67:91],axis=0),axis=1))+1
    left=np.r_[0,change]
    right=np.r_[change-1,len(t)-1]
    mask=t[right]-t[left]>=100*MS
    return [[int(t[a]),int(t[z])] for a,z in zip(left[mask],right[mask])]

def check(base,window=None):
    direct=base/'定向遥测实录'
    pm,dm=[yaw.read(folder/'session.json') for folder in (base,direct)]
    pc,dc=[yaw.read(folder/'capture.json') for folder in (base,direct)]
    if not(pm['device']==dm['device']=='P30W-C0-HW0D3' and
           pm['boot_id']==dm['boot_id'] and pm['capture_id']==dm['parent_capture_id'] and
           pm['source_kind']==dm['source_kind']=='real' and pm['capture_id']!=dm['capture_id']):
        raise ValueError('capture identity')
    for src,c in [(base,pc),(direct,dc)]:
        if c['state'] not in ('completed','incomplete') or 'stop_mono_ns' not in c:
            raise ValueError('only sealed captures')
        if len(list((src/'raw').glob('*.jsonl.gz')))!=c['closed_segments']: raise ValueError('shards')
    main,b,arb=load(base,window)
    alt,b2,_=load(direct,window,True)
    h,t=main[:2]
    h2,t2=alt[:2]
    if not window and (len(h)!=pc['frames'][IMU] or len(h2)!=dc['frames'][IMU]
                       or len(arb[0])!=pc['frames'][SE2]): raise ValueError('counts')
    start=pc['start_mono_ns']
    first=yaw.analyse(start,*main,*arb)
    second=yaw.analyse(start,*alt,*arb)
    journal=edges(direct,dm,h2,t2,window)
    if not window and any(row['count']!=dc['frames'][name] for name,row in journal.items()):
        raise ValueError('edge counts')
    result=dict(source=str(base),parent_capture_id=pm['capture_id'],direct_capture_id=dm['capture_id'],
                start_mono_ns=start,parent_state=pc['state'],direct_state=dc['state'],
                window=window,paired=pair(t,h,b,t2,h2,b2),direct_edges=journal,
                parent=first,direct=second,comparison=[],in_place_verified=False)
    for report,tt,raw in [(first,t,b),(second,t2,b2)]:
        report['freeze_board_ns']=frozen(tt,raw)
    for r1,r2 in zip(first['turns'],second['turns'],strict=True):
        if r1['command_board_ns']!=r2['command_board_ns']: raise ValueError('arbiter mismatch')
        i,j=r1['command_board_ns']
        left=i-yaw.WINDOW
        right=j+2*yaw.NS
        if r1['sequence']<len(first['turns']):
            right=min(right,first['turns'][r1['sequence']]['command_board_ns'][0])
        m=(t>=left)&(t<right)
        n=(t2>=left)&(t2<right)
        paired=pair(t[m],h[m],b[m],t2[n],h2[n],b2[n])
        faults={name:[v for v in row['issues'] if left<=v['board_ns']<right]
                for name,row in journal.items()}
        for r,src,report in [(r1,base,first),(r2,direct,second)]:
            if src==direct and faults[IMU]: r['issues'].append('direct_imu_edge')
            if any(a<right and z>=left for a,z in report['freeze_board_ns']): r['issues'].append('imu_freeze')
            if paired['different_payload']: r['issues'].append('payload_disagreement')
            if 'window_host_ns' in r:
                begin,end=r['window_host_ns']
                try:
                    _check_capture_events(base,{SE2},begin,end-1)
                    _check_capture_events(src,{IMU},begin,end-1)
                except _Unavailable:
                    r['issues'].append('capture_discontinuity')
            if r['issues']:
                r.update(measured_deg=None,signed_turns=None)
                for cross in r.get('crossings',[]): cross['strict']=False
        def difference(key):
            return r1[key]-r2[key] if r1.get(key)!=None and r2.get(key)!=None else None
        result['comparison'].append(dict(sequence=r1['sequence'],direction=r1['direction'],paired=paired,
            command_board_ns=[i,j],command_host_ns=r1['command_host_ns'],offset_s=r1['offset_s'],
            direct_edge_issues=faults,parent_minus_direct_deg=difference('measured_deg'),
            diagnostic_parent_minus_direct_deg=difference('diagnostic_unwrapped_deg')))
    return result

if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2,ensure_ascii=False,allow_nan=False))
