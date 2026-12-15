"""Recompute every graph schedule and braking boundary without the trial or feed modules."""
from pathlib import Path
import csv,json,hashlib,sys
import numpy as np

D=10**6
def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def read(p):
    return json.loads(p.read_bytes())
def lines(p):
    with p.open() as f:return list(map(json.loads,f))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def verify(folder):
    plan=read(folder/'plan.json')
    for k,v in plan['code'].items():assert digest(Path(k))==v
    for k,v in plan['agent'].items():assert digest((Path.home() / 'Workspace/RoboDog/Tools/patrol_agent')/k)==v
    original=folder.parent/'时效分解01'
    assert digest(original/'hashes.json')==plan['vision_sha256']
    schedules={}
    faults=[(int(r['at_ns']),r['kind']) for r in table(folder/'faults.csv')]
    for tag in ('original1','fused1','fused2','original2'):
        rows=lines(folder/f'{tag}.jsonl')
        source=lines(original/f'{tag}.jsonl')
        assert len(source)==len(rows)==576
        schedules[tag]=rows
        for i,(r,s) in enumerate(zip(rows,source)):
            shift=s['origin']-s['base']
            assert i==s['batch']==r['batch'] and r['seq']==i+4473
            assert r['ready_ns']==s['done']+shift
            assert r['alarm']==any(x['full']['alarm'] for x in s['views'])
            assert [w[0] for w in r['early']]==[ts+shift for ts,x in zip(s['first_times'],s['views']) if x['first']['alarm']]
    print('input schedules',len(schedules)*576,'faults',len(faults))
    active=read(folder/'results.json')+read(folder/'routes.json')
    cold=read(folder/'cold.json')['results']
    cad=read(folder/'cadence.json')['results']
    assert (len(active),len(cold),len(cad))==(432,12,4)
    traces=decisions=ticks=0
    for item in active+cold:
        moving='case' in item
        case=item['case'] if moving else item['tag']
        name='-'.join([item['id'],item['method'],case])
        root=folder/(('routes' if item['id']<'P31' else 'traces') if moving else 'cold')
        rec=lines(root/(name+'.jsonl'))
        with np.load(root/(name+'.npz'),allow_pickle=False) as raw:
            q=raw['plant'];u=raw['request'];cmd=raw['command'];warm=raw['warm']
            assert raw['mit'].shape==(len(q),16,6) and np.isfinite(raw['mit']).all()
            assert len(set(raw['axis']))==16 and q.shape==(len(cmd),45)
            initial=raw['initial']
        assert np.isfinite(q).all() and q[:,2].min()>.25
        speed=np.linalg.norm(q[:,7:9],axis=1)
        rates=np.vstack([warm,np.c_[speed,abs(q[:,12])]])
        quiet=np.all(rates<=[.01,.05],axis=1)
        ix=item['trigger_ms']//20 if moving else 0
        origin=item['clock_ns'] if moving else item['start_ns']
        batch=item['batch'] if moving else 0
        used=[e for e in rec if e['t']>=20*ix]
        assert len(used)==len(q)-ix
        stamp=origin+np.arange(len(used),dtype='int64')*20*D
        clip=schedules[item['tag']][batch+int(case=='loss'):]
        expected=[r['batch'] for r in clip if r['ready_ns']<=stamp[-1]]
        assert expected==[b for e in used for b in e['observation']['full']]
        if not moving:assert len(expected)==576
        early=sorted((x[0],r['batch']) for r in clip for x in r['early'])
        expected_faults=[x for x in faults if x[0]>=origin]
        prev=origin-1
        last=None
        for j,e in enumerate(used):
            t=stamp[j];i=j+ix;d=e['observation'];r=e['reply']
            assert e['t']==20*i and e['stopped']==bool(quiet[80+i-25:80+i].all())
            assert d['alerts']==[k for at,k in early if prev<at<=t]
            assert d['telemetry']==[k for at,k in expected_faults if prev<at<=t]
            for b in d['full']:
                last=schedules[item['tag']][b]
                assert prev<last['ready_ns']<=t
            if last:
                assert last['batch']==d['batch']
                assert d['age_ns']==t-last['stamp_ns']+last['conversion_ns']
            if not r['permit']:assert not np.any(u[i])
            if r['permit'] and item['method']!='legacy':
                assert d['proof'] and d['admit'] and not d['telemetry']
                if last is not None:
                    assert d['full'] and not last['alarm'] and last['strict_links'] and not last['invalid']
                    assert 0<=d['age_ns']<=230*D
                else:assert moving and t-origin<=230*D
                if item['method']=='early':assert not d['alerts']
            prev=t
        ticks+=len(q);traces+=1;decisions+=len(rec)
        prior=np.vstack([np.zeros(3),cmd[:-1]])
        np.testing.assert_array_equal(prior+np.clip(u-prior,[-.02,-.02,-.04],[.02,.02,.04]),cmd)
        if moving:
            stop=next(n for n,e in enumerate(used) if not e['reply']['permit'])
            assert 20*stop==item['decision_ms'] and not np.any(u[stop+ix:])
            assert all(not e['reply']['permit'] and 'STOP' in e['reply']['effects'] for e in used[stop:])
            i=stop+ix
            tail=np.flatnonzero(cmd[i:].any(axis=1))
            assert (20*(tail[-1]+1) if tail.size else 0)==item['tail_ms']
            still=[j for j,e in enumerate(used[stop:]) if e['stopped']]
            assert item['quiet_ms']==still[0]*20<=2200 and still==list(range(still[0],len(used)-stop))
            for z,k in ((ix,'from_stamp_m'),(i,'peak_m')):
                assert abs(np.linalg.norm(q[z:,:2]-q[z-1,:2],axis=1).max()-item[k])<1e-11
            assert item['braked'] and item['initial_mps']>.135
        else:
            assert int(np.any(u,axis=1).sum())==item['requested']
            if item['method']!='legacy':assert not np.any(cmd)
    for item in cad:
        a='P31-cadence-'+item['tag']
        b='P31-strict-'+item['tag']
        doc=lines(folder/'cadence'/(a+'.jsonl'))
        assert len(doc)==290 and not any(e['reply']['permit'] for e in doc)
        assert [e['t'] for e in doc if e['t']%200]!=[] and doc[1]['t']==item['first_veto']
        with np.load(folder/'cadence'/(a+'.npz')) as x,np.load(folder/'cold'/(b+'.npz')) as y:
            for k in x.files:np.testing.assert_array_equal(x[k],y[k])
            ticks+=len(x['plant'])
        traces+=1;decisions+=len(doc)
    scheduler=table(folder/'legacy_graph.csv')
    assert len(scheduler)==144 and sum(int(z['matched_requests']) for z in scheduler)==35010
    for r in scheduler:
        name=r['id']+'-legacy-'+r['case']+'.jsonl'
        old=lines(folder/'legacy_graph'/name)
        src=folder/('routes' if r['id']<'P31' else 'traces')/name
        assert digest(src)==r['source_sha']
        i=0
        for e in lines(src):
            if i+1<len(old) and old[i+1]['t']<=e['t']:i+=1
            assert e['reply']['permit']==old[i]['reply']['permit']
        assert i+1==len(old)
    print('physical trajectories',traces,'steps',ticks,'agent calls',decisions)
    with np.load(folder/'poll.npz') as z:
        checks=0
        for r in table(folder/'phases.csv'):
            tag,m,phase=r['tag'],r['method'],r['phase_ms']
            data=z[f'{tag}_{m}_{phase}']
            ts=np.array([v['ready_ns'] for v in schedules[tag]])
            ix=np.searchsorted(ts,data[:,0],side='right')-1
            np.testing.assert_array_equal(ix,data[:,1])
            np.testing.assert_array_equal(np.diff(ix,prepend=-1),data[:,3])
            assert data[:,5].sum()==8 and data[:,4].sum()==871 and data[:,3].sum()==576
            assert np.all(np.diff(data[:,6])<=0)
            if m!='legacy':
                ok=data[:,6]!=0
                assert ok.sum()<=1 and (data[ok,2]<=230*D).all() and (data[ok,3]==1).all()
            checks+=len(data)
    print('phase schedules',240,'ticks',checks,'all matched')


if __name__=='__main__':verify(Path(sys.argv[1]))
