"""Read-only verifier for the frozen patrol tasks. A stored pair need not be received."""
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

MAIN=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_jointpatrol/main'
PINS={
    '新图':(96,'a9eaf0cd342eb6bc054bf632103e471878a18273a74b8e4802892545f21b56c5',
            'b722e4aeaad003f89e09f827c9c2304a49d9790d2c86ad2000244c8ffbe78dbc'),
    '面板':(8,'83b68e8ce2873e9f6c03b879570f573bbe39d5ba3068ae7157d984549d4fd2d5',
            '3c2f9a1784394ea57ac14b3aa2e52548931d190bdde571d94ee84d391c3397b6'),
    '旧图':(24,'9a5e236ccbd647d6d21f732e0d5458ccdbe956779c318898546e08db0dd49143',
            '08b8c4a6dc5d2e96c778fa1c0b080befd598ef164d315012526012f7591219ab')}
BG=np.empty((54,96,3),dtype=np.uint8)
BG[:27]=[116,128,143]
BG[27:]=[80,92,96]
NS=1_000_000


def require(ok,what):
    if not ok:raise ValueError(what)


def grid(clock,end):
    """Strict tick count, including both lenses at the final grid point."""
    i=np.arange(2*(end//100+1))
    require(clock.shape==(len(i),4) and np.array_equal(clock[:,0],i//2*100) and
            np.array_equal(clock[:,1],i%2) and np.isin(clock[:,2:],[0,1,2]).all(),'incomplete grid')
    return True


def nonbackground(rgb):
    require(rgb.dtype==np.uint8 and rgb.ndim==4 and rgb.shape[1:]==BG.shape,'wrong frame')
    flags=np.empty(len(rgb),bool)
    for i in range(0,len(rgb),256):
        flags[i:i+256]=np.any(rgb[i:i+256]!=BG,axis=(1,2,3))
    return flags


def delivery(ready,times,indices,end):
    """indices count from first nonnegative exposure, -1 before first arrival."""
    require(np.all(np.diff(ready)>0) and np.array_equal(times,np.arange(0,end+1,20)) and
            np.array_equal(indices,np.searchsorted(ready,times*NS,side='right')-1),'timing')
    arrived=int((ready<=end*NS).sum())
    require(np.unique(indices[indices>=0]).size==arrived,'skipped serial')
    seen=indices[:-1]
    observed=np.unique(seen[seen>=0]).size
    return dict(arrived=arrived,pending=len(ready)-arrived,
                terminal_only=arrived-observed,observed=observed)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs():
    out=[]
    for name,(n,design,receipt) in PINS.items():
        base=MAIN/name
        spec,items=base/'设计.json',base/'回执.json'
        require(sha(spec)==design and sha(items)==receipt,'trial changed')
        saved=json.loads(items.read_bytes())
        keys=[v['episode'] for v in saved]
        require(len(saved)==n and len({tuple(k[:3]) for k in keys})==n and
                keys==json.loads(spec.read_bytes())['jobs'],'duplicate or missing trials')
        out.extend((name,item) for item in saved)
    return out


def score(job):
    name,item=job
    batch,site,kind=item['episode'][:3]
    folder=MAIN/name/batch/'medium'/kind/'lookout/mask/alert'
    source=folder/(site+'-rgb.npz')
    trace,=folder.glob('**/'+site+'_sr9_flat_clean/trace.npz')
    queue=trace.parent.parent/'async.npz'
    record=item['rec']['record']['record']
    rgb_sha,trace_sha=sha(source),sha(trace)
    require(site==record['site'] and rgb_sha==record['exposure'] and
            trace_sha==record['trace'],'prior hashes')
    with np.load(trace,allow_pickle=False) as f:
        ob=f['observations'];pairs=f['pairs'];plant=f['plant']
        require(f['columns'][13:16].tolist()==['front','rear','serial'],'schema')
    end=len(ob)*20
    require(len(plant)==len(ob) and np.array_equal(ob[:,0],np.arange(0,end,20)) and
            np.isfinite(plant[:,:2]).all(),'plant')
    with np.load(source,allow_pickle=False) as f:
        clock=f['clock']
        grid(clock,end)
        marks=nonbackground(f['rgb'])
    require(len(marks)==len(clock),'image count')
    t,lens,raw,vote=clock.T
    n=len(t)//2
    with np.load(queue,allow_pickle=False) as f:
        cap=f['capture'];u=f['updates']
    require(cap.shape==(n+6,7) and np.array_equal(cap[:,0],np.arange(len(cap))) and
            np.array_equal(cap[:,1],np.arange(len(cap))*100-600) and
            np.all(cap[:,2]==(cap[:,1]-4)*NS) and np.all(cap[:,6]==1) and
            np.all(cap[:,3]>=cap[:,1]*NS) and np.array_equal(cap[6:,4:6],vote.reshape(n,2)),'capture')
    require(pairs.shape==(len(cap)*2,6) and np.array_equal(pairs[:,0],np.repeat(cap[:,0],2)) and
            np.array_equal(pairs[12:,1],lens) and np.array_equal(pairs[12:,2],t-4*lens) and
            np.array_equal(pairs[12:,4],vote) and np.all(pairs[:,5]==1) and
            np.allclose(pairs[:,3],np.repeat(cap[:,3]/NS,2),rtol=0,atol=1e-8),'exposure log')
    require(np.array_equal(u[:,0],np.arange(-600,end+1,20)) and
            np.array_equal(u[:,1],np.searchsorted(cap[:,3],u[:,0]*NS,side='right')-1) and
            np.array_equal(ob[:,15],u[30:-1,1]) and np.all(ob[:,15]>=0) and
            np.array_equal(ob[:,13:15],cap[ob[:,15].astype(int),4:6]),'recorded flags')
    delivered=delivery(cap[6:,3],u[30:,0],np.maximum(u[30:,1]-6,-1),end)
    tail=t>20000
    travel=np.linalg.norm(np.diff(plant[999:,:2],axis=0),axis=1).sum()
    delay=(cap[6:,3]-cap[6:,2])/NS
    r=dict(group=name,batch=batch,site=site,kind=kind,end_ms=end,saved_pairs=n,
           post20_pairs=int(tail.sum()//2),post20_nonbg=int(marks[tail].sum()),
           post20_flags=int(np.count_nonzero(vote[tail])),post20_path_m=round(float(travel),6),
           front_nonbg=int(marks[::2].sum()),rear_nonbg=int(marks[1::2].sum()),
           last_nonbg_ms=int(t[marks].max()) if marks.any() else None,
           front_alert=int((vote[::2]==1).sum()),rear_alert=int((vote[1::2]==1).sum()),
           unknown=int((vote==2).sum()),raw_changed=int((raw!=vote).sum()),
           nonbg_no_flag=int((marks&(vote==0)).sum()),bg_flag=int((~marks&(vote!=0)).sum()),
           **delivered,last_ready_ms=cap[-1,3]/NS,last_saved_ms=int(t[-1]),
           last_update=int(u[-1,1]),last_observation=int(ob[-1,15]),
           median_latency_ms=float(np.median(delay)),p95_latency_ms=float(np.percentile(delay,95)),
           source=source.relative_to(MAIN).as_posix(),trace=trace.relative_to(MAIN).as_posix(),
           exposure_sha=rgb_sha,trace_sha=trace_sha,async_sha=sha(queue),receipt_sha=PINS[name][2])
    return r,delay


def main(path):
    require(not path.exists(),'new CSV required')
    with ProcessPoolExecutor(3) as pool:
        rows,delays=zip(*pool.map(score,jobs()))
    with path.open('x',encoding='utf-8-sig',newline='') as out:
        writer=csv.DictWriter(out,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    keys=['saved_pairs','post20_pairs','post20_nonbg','post20_flags','front_nonbg','rear_nonbg',
          'front_alert','rear_alert','unknown','raw_changed','nonbg_no_flag','bg_flag',
          'arrived','pending','terminal_only','observed']
    for g in [*PINS,'all']:
        data=[r for r in rows if g=='all' or r['group']==g]
        print(g,len(data),dict((k,sum(r[k] for r in data)) for k in keys))
    print('latency ms',np.percentile(np.concatenate(delays),[0,50,95,100]).tolist())
    print('background',hashlib.sha256(BG.tobytes()).hexdigest())


if __name__=='__main__':main(Path(sys.argv[1]))
