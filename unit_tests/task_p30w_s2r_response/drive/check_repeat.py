"""Check the native repetition pattern without the drive estimator."""
from s2r_passage.ground_raw import D,PINS,sha,NAMES
from pathlib import Path
import numpy as np
import csv
here=Path(__file__).resolve().parent
with (here/'正式/来源.csv').open(encoding='utf-8-sig') as f:
    row,=[r for r in csv.DictReader(f) if r['series']=='D12']
path=D/'备份/全场母源.npz'
assert sha(path)==PINS[path]==row['source_sha']
with np.load(path) as z:
    assert list(z['joint_names'])==NAMES
    i,j=z['send_ns'].searchsorted([int(row[k]) for k in ('start_ns','end_ns')])
    t=z['send_ns'][i:j]
    repeat=np.logical_and.reduce([np.diff(z[k][i-1:j],axis=0)==0 for k in ('q','dq','tau')])
    v=z['dq'][i:j]
    err=z['err_num'][i:j]
    status=z['state_num'][i:j]
    kt=z['raw_target_send_ns'];mit=z['raw_target']
    assert not np.any(err) and (status==4096).all()
leg=np.arange(16)%4!=3
active=repeat&(abs(v)>np.where(leg,.05,.03))
with (here/'正式/逐轴.csv').open(encoding='utf-8-sig') as f:
    rows={r['axis']:int(r['moving_repeat']) for r in csv.DictReader(f) if r['series']=='D12' and r['phase']=='total'}
assert [rows[k] for k in NAMES]==active.sum(axis=0).tolist()
for label,flag in [('slow excluded',active[:,leg].sum(1)>=8),('all twelve equal',repeat[:,leg].all(1)),
                   ('all twelve equal and at least eight moving',repeat[:,leg].all(1)&(active[:,leg].sum(1)>=8))]:
    starts=np.flatnonzero(np.diff(np.r_[0,flag])==1)
    ends=np.flatnonzero(np.diff(np.r_[flag,0])==-1)
    lengths=ends-starts+1
    print(label,'frames',flag.sum(),'groups',len(starts),'length histogram',np.bincount(lengths),
        'interval ms',np.round(np.percentile(np.diff(t[starts])*1e-6,[0,25,50,75,100]),3),
        'wheel changed',np.sum(flag&~repeat[:,~leg].all(1)))
    print('first twenty indices',starts[:20])
    a=kt.searchsorted(t[starts],'right')-1;b=kt.searchsorted(t[ends],'right')-1
    print('MIT leg changed within run',np.any(mit[a][:,leg,:6]!=mit[b][:,leg,:6],axis=(1,2)).sum())
assert len(t)==26100
from s2r_passage.ground_raw import INPUT,FILES
with (here/'正式/来源.csv').open(encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        source=path if r['series']=='D12' else INPUT/(FILES[r['series']]+'.npz')
        assert sha(source)==PINS[source]
        with np.load(source) as z:
            i,j=z['send_ns'].searchsorted([int(r[k]) for k in ('start_ns','end_ns')])
            t=z['send_ns'][i:j]
            same=np.logical_and.reduce([np.diff(z[k][i-1:j],axis=0)==0 for k in ('q','dq','tau')])
            moving=abs(z['dq'][i:j][:,leg])>.05
        flag=same[:,leg].all(1)
        starts=np.flatnonzero(np.diff(np.r_[0,flag])==1)
        ends=np.flatnonzero(np.diff(np.r_[flag,0])==-1)
        run3=starts[ends-starts==2]
        first=int(run3[0]);pred=np.arange(first,len(t)-2,256)
        print(r['series'],len(t),'frames',flag.sum(),'groups',len(starts),'triples',len(run3),
              'prior peak first',first,'pred',len(pred),'matched',len(np.intersect1d(pred,run3)),
              'distinct modulo',np.unique(run3%256),'wheel change',np.sum(flag&~same[:,~leg].all(1)),
              '8 moving',np.sum(flag&(moving.sum(1)>=8)))
        with np.load(source) as z:
            u=z['raw_target'];tm=z['raw_target_send_ns'];st=z['heart'][i:j]
            aligned=tm.searchsorted(t[run3],'right')-1
            heart=u[aligned,0,6].astype(int)
            print('feedback start',i,'source index',i+first,'end',int(i+run3[-1]),'mod256',(i+first)%256,
                  'first last ns',t[first],t[run3[-1]],'heart state',np.unique(st),
                  'MIT heart n',len(np.unique(heart)),'first',heart[:6],'delta mod200',np.unique(np.diff(heart)%200),
                  'moved wheel in all triples',np.sum(~same[run3[:,None]+np.arange(3)][:,:,~leg].all(2)))
            assert np.array_equal(run3,pred)
