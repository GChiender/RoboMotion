"""Read only historical C turns. Do not compare order between different queues."""
import argparse
import csv
import gzip
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

HERE=Path(__file__).resolve().parent
SESSION=Path.home()/'Workspace/RoboDog/实验/P30W_运动采集/步控_20261212T022002_376950376Z'
SOURCE=SESSION/'离线仿真/跨场同指令验证_01'
DEST=SOURCE/'策略与实机指令复核/仲裁核验'
TRIALS=('原地右转60度_001','原地右转60度_002','原地左转60度_002','原地左转60度_003')
MS=1_000_000


def require(ok,reason):
    if not ok:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def align(packets, target):
    se2,mit=[],[]
    last=-1
    for order,(stream,(t,_,mono,v)) in enumerate(packets):
        require(t>0 and mono>=last,'invalid clock')
        last=mono
        if stream=='cmd':
            se2.append((order,t,mono,v))
        elif stream=='target':
            mit.append((order,t,mono,v))
    require(se2 and mit,'missing stream')
    order,t,h,v=map(np.array,zip(*se2))
    index,mt,mh,mv=map(np.array,zip(*mit))
    relevant=target['raw_target_send_ns']
    require(len(relevant)>0 and all((np.diff(z)>0).all() for z in (mt,t,relevant)),'board clock')
    require(v.shape==(len(t),3) and np.isfinite(v).all(),'bad velocity')
    take=mt.searchsorted(relevant)
    require((take<len(mt)).all() and np.array_equal(mt[take],relevant),'MIT missing in parent')
    require(np.array_equal(mv[take],target['raw_target']),'MIT payload mismatch')
    require(t[0]<=relevant[0] and t[-1]>=relevant[-1],'insufficient SE2 margin')
    return dict(order=order,send_ns=t,mono_ns=h,velocity=v,
                primary_target_order=index[take],primary_target_mono_ns=mh[take])


def read_trial(name):
    require(name in TRIALS,'not a development turn')
    sys.path.insert(0,str(HERE.parents[2]/'Tools/p30w_motion'))
    from prepare import packets
    sys.path.pop(0)
    folder=SOURCE/'输入'
    meta=json.loads((folder/(name+'.json')).read_text())
    require(meta['capture_id']=='2de55b108fce4a01a1c92836c11f00aa' and meta['trial']['name']==name,
            'source identity changed')
    native=folder/(name+'.npz')
    require(sha(native)==meta['native_sha256'],'native changed')
    with np.load(native,allow_pickle=False) as f:
        w=dict(f)
    hashes={Path(k):v for k,v in meta['sha256'].items()}
    # Tail extraction originally pinned only the shard overlapping the release.
    if name==TRIALS[1]:
        hashes[SESSION/'raw/000643.jsonl.gz']='6bd8824972849896260975daf378cad1a17cfba890b2f50a79d79bc395cced02'
    primary=sorted(p for p in hashes if p.parent==SESSION/'raw')
    require(all(SESSION in p.parents and p.resolve()==p and sha(p)==v for p,v in hashes.items()),
            'old turn source changed')
    first=meta['trial']['start_ns']-200*MS
    end=meta['tail']['window']['host_deadline_ns']+120*MS
    data=align(packets(primary,first,end,{},Counter()),w)
    return data,w,meta,primary,first,end

def single_move(mask):
    cuts=np.flatnonzero(mask[:-1]!=mask[1:])+1
    require(len(cuts)==2 and not mask[0] and not mask[-1],'expected one bracketed movement')
    return cuts.tolist()


def steps(v,expected):
    require(v.shape==(len(v),3) and (v[:,:2]==0).all(),'unexpected translation')
    require(((v[:,2]==expected)|(v[:,2]==0)).all(),'unexpected ramp or yaw')
    return single_move(v[:,2]!=0)


def sdk(log,expected):
    require(all(b['host_mono_ns']>=a['host_mono_ns'] for a,b in zip(log,log[1:])), 'log order')
    attempts=[r for r in log if r['event']=='send_attempt']
    sent=[r for r in log if r['event']=='sent']
    require(len(attempts)==len(sent)>0,'failed command attempt')
    for i,(a,b) in enumerate(zip(attempts,sent),1):
        require(a['seq']==b['seq']==i and a['host_mono_ns']<=b['host_mono_ns']
                and all(a[k]==b[k] for k in ('phase','x','y','yaw')),'inconsistent SDK send')
    start,stop=steps(np.array([[r[k] for k in ('x','y','yaw')] for r in sent]),expected)
    require(sent[start]['phase']=='move' and sent[stop]['phase']=='post','unexpected SDK phase')
    return [sent[start],sent[stop]],len(sent)


def analyze(x,w,log,expected):
    require(abs(expected)==.18,'unexpected speed')
    se2=x['send_ns']
    mit=w['raw_target_send_ns']
    y=w['raw_target']
    maxima={}
    for label,t,limit in [('se2_board',se2,100),('se2_host',x['mono_ns'],100),
                          ('mit_board',mit,4),('mit_host',w['raw_target_mono_ns'],20)]:
        gaps=np.diff(t)
        require(len(gaps) and gaps.min()>=int(label.endswith('board')) and gaps.max()<=limit*MS,label)
        maxima[label]=float(gaps.max()/MS)
    require(y.shape==(len(mit),16,7) and np.isfinite(y).all(),'MIT schema')
    heart=y[:,:,6]
    require((heart==heart[:,:1]).all() and ((heart>=0)&(heart<200)&(heart%1==0)).all()
            and (np.diff(heart[:,0])%200==1).all(),'MIT sequence')
    active=(y[:,3::4,1]!=0).any(axis=1)
    require((y[:,3::4,4]==np.where(active[:,None],3.,5.)).all()
            and (y[:,np.arange(16)%4!=3,5]==np.where(active[:,None],110.,150.)).all(),
            'wheel velocity / damping / leg effort limit signatures disagree')
    wire,nsent=sdk(log,expected)
    move=steps(x['velocity'],expected)
    target=single_move(active)
    out=dict(sent=nsent,max_interval_ms=maxima,yaw=expected,n_se2=len(se2),n_mit=len(mit),
             nonzero_se2=move[1]-move[0],nonzero_mit=target[1]-target[0])
    change=np.flatnonzero((np.diff(y[:,:,:6],axis=0)!=0).any(axis=(1,2)))+1
    for label,s,i,j in zip(('start','stop'),wire,move,target):
        require(s['host_mono_ns']<=x['mono_ns'][i],'echo received before sent')
        p=change[change<j]
        require(mit[j]>=se2[i],'target transition predates SE2')
        out[label]=dict(sent_ns=s['host_mono_ns'],sdk_seq=s['seq'],
                        se2_board_ns=int(se2[i]),se2_prev_board_ns=int(se2[i-1]),
                        se2_rx_ns=int(x['mono_ns'][i]),se2_index=i,
                        se2_minus_sdk_rx_ms=float((x['mono_ns'][i]-s['host_mono_ns'])/MS),
                        mit_board_ns=int(mit[j]),mit_prev_board_ns=int(mit[j-1]),mit_index=j,
                        mit_minus_se2_ms=float((mit[j]-se2[i])/MS),
                        prior_update_minus_se2_ms=float((mit[p[-1]]-se2[i])/MS) if len(p) else None)
    return out

def crosscheck(x,idx,rows):
    ar=idx['arbitrated']
    require(ar['valid']==len(rows)>0 and ar['invalid']==ar['gap_count']==0,'export status')
    keep=(x['mono_ns']>=idx['start_ns'])&(x['mono_ns']<idx['end_ns'])
    require(all(r['topic']=='latentos/mc/se2_velocity_command' for r in rows),'export topic')
    require(np.array_equal([r['send_time_ns'] for r in rows],x['send_ns'][keep])
            and np.array_equal([r['host_mono_ns'] for r in rows],x['mono_ns'][keep])
            and np.array_equal([[r[k] for k in ('x','y','yaw')] for r in rows],x['velocity'][keep]),
            'export data mismatch')
    return len(rows)


def audit_trial(name,folder,check):
    x,w,meta,primary,first,end=read_trial(name)
    t=meta['trial']
    trial=SESSION/'自动补录'/name
    log=[json.loads(s) for s in (trial/'commands.jsonl').read_text().splitlines()]
    rate=t['schedule']['slow_yaw_rad_s']
    require(rate==(-.18 if '右' in name else .18),'turn direction')
    r=analyze(x,w,log,rate)
    tail=meta['tail']
    require(r['stop']['sent_ns']==tail['sdk_zero_host_ns']
            and r['stop']['se2_board_ns']==tail['zero_echo_board_ns']
            and r['stop']['se2_rx_ns']==tail['zero_echo_host_ns'],'zero echo mismatch')
    idx_file=trial/'data/export.json'
    idx=json.loads(idx_file.read_text())
    require(t==json.loads((trial/'trial.json').read_text()) and t['run_uuid']==idx['run_uuid']
            and t['capture_id']==idx['capture_id']==meta['capture_id']
            and t['execution_status']==idx['execution_status']=='aborted','trial identity')
    export=trial/'data/arbitrated_se2.jsonl.gz'
    with gzip.open(export,'rt') as f:
        r['export_matches']=crosscheck(x,idx,[json.loads(s) for s in f])
    samples=[q for q in log if q['event']=='arbiter_sample']
    cuts=steps(np.array([[q[k] for k in ('x','y','yaw')] for q in samples]),rate)
    require(cuts[1]-cuts[0]==r['nonzero_se2'],'observer nonzero count mismatch')
    for label,k in zip(('start','stop'),cuts):
        edge=r[label]
        edge['observer_rx_ns']=samples[k]['receive_mono_ns']
        edge['observer_minus_primary_rx_ms']=(edge['observer_rx_ns']-edge['se2_rx_ns'])/MS
        edge['se2_minus_anchor_ms']=(edge['se2_board_ns']-meta['anchors'][0])/MS
        by_board=w['raw_target_send_ns'].searchsorted(edge['se2_board_ns'])
        by_order=x['primary_target_order'].searchsorted(x['order'][edge['se2_index']])
        edge['primary_receipt_minus_board_insert_index']=int(by_order-by_board)
    # No writes to raw files. Existing NPZ must match all fields exactly.
    file=folder/(name+'.npz')
    if not check and not file.exists():
        with file.open('xb') as f:
            np.savez(f,**x)
    with np.load(file,allow_pickle=False) as out:
        require(set(out.files)==set(x) and all(x[k].dtype==out[k].dtype
            and np.array_equal(x[k],out[k]) for k in x),'NPZ readback mismatch')
    r.update(name=name,run_uuid=t['run_uuid'],execution_status=t['execution_status'],
             max_host_queue_skew_ms=float(np.abs(x['primary_target_mono_ns']-w['raw_target_mono_ns']).max()/MS),
             host_window=[first,end],native_sha256=meta['native_sha256'],npz_sha256=sha(file),
             source_sha256={str(p):sha(p) for p in [SOURCE/'输入'/(name+'.json'),
                          idx_file,export,trial/'commands.jsonl',*primary]})
    return r


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true',help='verify saved output, never create or change files')
    args=p.parse_args()
    if not args.check:
        DEST.mkdir(exist_ok=True)
    rows=[audit_trial(name,DEST,args.check) for name in TRIALS]
    index=DEST/'audit.json'
    table=DEST/'仲裁时序.csv'
    headings='历史试次 边沿 SDK提交主机_ns SE2接收主机_ns 主机观测间隔_ms SE2板时_ns MIT切换板时_ns 板时差_ms 上一次MIT内容变化相对SE2_ms 收包与板时插入序差'.split()
    values=[[r['name'],label,e['sent_ns'],e['se2_rx_ns'],e['se2_minus_sdk_rx_ms'],e['se2_board_ns'],
             e['mit_board_ns'],e['mit_minus_se2_ms'],e['prior_update_minus_se2_ms'],
             e['primary_receipt_minus_board_insert_index']]
            for r in rows for key,label in [('start','开启'),('stop','归零')] for e in [r[key]]]
    if not args.check:
        with table.open('x',encoding='utf-8-sig',newline='') as f:
            csv.writer(f).writerows([headings,*values])
    with table.open(encoding='utf-8-sig',newline='') as f:
        require(list(csv.reader(f))==[list(map(str,row)) for row in [headings,*values]],'CSV changed')
    record=dict(script_sha256=sha(HERE/'command_audit.py'),table_sha256=sha(table),
                scope='development_only',independent_validation=False,
                order='parent packets filtered by host_window [start,end); never compare to directed order',
                rows=rows)
    if not args.check:
        with index.open('x') as f:
            json.dump(record,f,indent=2,ensure_ascii=False,allow_nan=False)
            f.write('\n')
    require(json.loads(index.read_text())==record,'index changed')
    for r in rows:
        print(r['name'],r['n_se2'],r['n_mit'],r['export_matches'],
              r['start']['mit_minus_se2_ms'],r['stop']['mit_minus_se2_ms'],r['npz_sha256'])


if __name__=='__main__':
    main()
