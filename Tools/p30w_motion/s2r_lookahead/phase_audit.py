"""Reconcile the old switch record and separate walking-end versus standing-start target errors."""
import csv,json,sys
from pathlib import Path
import numpy as np
from s2r_coasting.brake_sim import DEV,CHECK,read,labels,require,sha
from s2r_coasting.change_roll import HERE as CHANGE
from .phase_math import BRANCHES,gate
from .phase_roll import store


def read_csv(file):
    with file.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def crossed(real_end,real_start,sim_end,sim_start):
    a,b,c,d=(np.asarray(x) for x in (real_end,real_start,sim_end,sim_start))
    if any(x.shape!=(4,) or not np.isfinite(x).all() for x in (a,b,c,d)):raise ValueError('hip target')
    def peak(u,v):return float(max(abs(v-u)))
    return dict(real=peak(a,b),sim=peak(c,d),real_walk_sim_stand=peak(a,d),sim_walk_real_stand=peak(c,b),
                walk_error=peak(a,c),stand_error=peak(b,d),real_pair=[a.tolist(),b.tolist()],
                sim_pair=[c.tolist(),d.tolist()])


def verify(out):
    meta=json.loads((out/'回执.json').read_text())
    for k,v in meta['sha'].items():require(sha(out/k)==v,'evidence hash')
    require(len(list(out.glob('*.npz')))==42,'simulation count')
    require({k:len(read_csv(out/(k+'.csv'))) for k in meta['tables']}==
            dict(初态=24,触发=56,停车=392,逐轴=315,轮位=224,汇总=147),'coverage')
    old=CHANGE/'正式'
    receipt=old/'回执.json'
    require(sha(receipt)=='be6d222e794e5cb30d7935061f10f30b25c259a8a320aec20af83f83dc67ea79','historic source')
    require(sha(old/'切换.csv') in receipt.read_text(),'historic labels')
    previous={r['event']:r for r in read_csv(old/'切换.csv')}
    events={(r['event'],r['branch']):r for r in read_csv(out/'触发.csv')}
    for name,x in previous.items():
        e=events[name,'sr9']
        require((e['real_gate'],e['sim_gate'])==(x['real_both'],x['sr9_both']),'mismatch with old gates')
        require(int(e['sim_ns'])==int(x['sim_mit_ns']) and int(e['real_ns'])==int(x['mit_ns']),'clock')
    a=read_csv(out/'逐轴.csv')
    require(all(len([k for k in r if k.endswith('_joint') and np.isfinite(float(r[k]))])==16 for r in a),'axes')
    for r in read_csv(out/'初态.csv'):
        require(int(r['start_ns'])>int(r['last_ns'])>=int(r['anchor_ns'] or '0'),'lookahead')
    for b in BRANCHES:
        expected=3 if b in ('sr9','sr9B') else 7
        require(sum(int(events[e,b]['sim_gate']) for e in previous)==expected,'gate count')
        require(sum(int(events[e,b]['applied']) for e in previous)==expected*b.endswith('B'),'blend count')
    return events


def main(out):
    events=verify(out)
    result={}
    for keys in (DEV,CHECK):
        for key,raw,args,_ in read(keys):
            ids=[list(raw['joint_names']).index(x) for x in args['names'][:4]]
            with np.load(out/f'{key}_history.npz') as z:
                for n,(name,at) in enumerate(labels(raw,key).items()):
                    i=raw['raw_target_send_ns'].searchsorted(at)
                    j=z['tick'].searchsorted(z['switch'][n])
                    real=raw['raw_target'][i-1:i+1,ids,0]
                    sim=z['mit'][j-1:j+1,:4,0]
                    item=crossed(*real,*sim)
                    item.update(axes=args['names'][:4],real_ns=int(at),sim_ns=int(z['tick'][j]))
                    e=events[name,'history']
                    require(item['real']==float(e['real_hip_rad']) and item['sim']==float(e['raw_hip_rad']),'contrast')
                    result[name]=item
    store(out/'髋判别.json',dict(unit='rad',branch='history',events=result,
            scope='Post-run arithmetic only. Neither crossed value is a feasible new controller trajectory.'))
    print('PASS 42 runs, 8 baseline events and 315 complete axis windows')


if __name__=='__main__':main(Path(sys.argv[1]))
