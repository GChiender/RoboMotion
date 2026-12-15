"""Post-hoc C184 right turn, not a blind test. Controller sees only SE2 after opening."""
import gzip
import json
from unittest.mock import patch
import numpy as np

from s2r_sweep.clock_math import parity,prefix,jumps,MS
from s2r_transfer import sessions as src
from s2r_passage.ground_math import span,rotation
from s2r_cycle.reclock import PHASE
from s2r_jointpatrol import turn_sim as sim,turn_score
from s2r_prefix import score
from .real_inventory import ROOT,table

require = src.require


def opening(t,x,a):
    phase,_,_ = prefix(t,x,a)
    even,odd = parity(t,x,a,phase)
    require(max(even,odd)>=40 and min(even,odd)==0,'parity')
    start = a + phase-PHASE + (10*MS if odd else 0)
    return start+np.arange(301)*20*MS


def archive():
    file = ROOT/src.SOURCES['C'][0]/'raw/000184.jsonl.gz'
    require(src.sha(file)==src.SOURCES['C'][2][184],'C184 original')
    data = {k:[] for k in src.FIELDS}
    with gzip.open(file) as f:
        for line in f:
            _,_,topic,payload=json.loads(line)
            key = src.TOPICS[topic]
            data[key].append(src.decode(key,bytes.fromhex(payload)))
    raw = dict(joint_names=src.NAMES)
    for key,name,stamp in [('cmd','cmd','cmd_t'),('target','raw_target','raw_target_send_ns'),
                           ('state','state','send_ns'),('imu','raw_imu','raw_imu_send_ns')]:
        raw[stamp],raw[name] = map(np.array,zip(*data[key]))
    raw['q'] = raw['state'][:,:,0]
    raw['dq'] = raw['state'][:,:,1]
    raw['pose'] = raw['q'].copy()
    raw['pose'][:,3::4] = raw['dq'][:,3::4]
    return raw


def run(folder,here):
    r = archive()
    ct = r['cmd_t']
    cmd = r['cmd']
    on,off = ct[np.diff(cmd[:,2]!=0,prepend=False)]
    require(np.all(cmd[:,:2]==0.) and cmd[:,2].min()==-1 and cmd[:,2].max()==0.,'C184 SE2')
    mt,m = r['raw_target_send_ns'],r['raw_target']
    t = opening(mt,m,on-200*MS)
    gaps = {}
    for key,gap,history in [('send_ns',4,120),('raw_imu_send_ns',10,130),
                            ('raw_target_send_ns',4,2000),('cmd_t',50,3020)]:
        stamps = r[key]
        ix = span(stamps,t[0]-history*MS,t[-1]+20*MS,gap*MS)
        gaps[key] = np.diff(stamps[ix]).max()/MS
        if key=='raw_target_send_ns':
            require(jumps(m[ix])==0,'counter')
    _,_,template,_ = sim.archive('CL2')
    args = dict(t=t,names=template['names'],params=template['params'],
                cmd=dict(cmd=cmd,cmd_board_ns=ct))
    with patch.object(sim.prior.past,'HERE',here),patch.object(sim,'HERE',here):
        initial = sim.prior.inputs('C184',r,args)
        z = sim.integrate(args,initial,'base',None,None)
    require(z['events'].shape == (1,6) and z['events'][0,4]==0,'free branch')
    axes=[]
    summary = turn_score.whole(dict(sequence='C184',arm='base'),z,r,args,axes)
    table(folder/'补段逐轴.csv',axes)
    state = z['history'][::40]
    v = score.aligned(r,dict(t=t,x=state,axes=args['names'],tick=z['tick'],mit=z['mit']))
    k = z['tick'].searchsorted(t[1:],'right')-1
    age = np.c_[t[1:]-z['tick'][k],t[1:]-mt[v['k'][k]]]/MS
    require(age.min()>=0 and age.max()<=10 and max(abs(v['offset']))<=1,'clock')
    it = r['raw_imu_send_ns']
    i = it.searchsorted(t[1:],'right')-1
    real = np.c_[v['actual'][1:,12:],r['raw_imu'][i,5]]
    model = np.c_[v['sim'][1:,12:],state[1:,9]]
    angles = [rotation(s,q,t[0],t[-1]) for s,q in
              [(it,r['raw_imu'][:,6:10]),(t,state[:,[4,5,6,3]])]]
    summary.update(on=on,off=off,real_angle=angles[0],sim_angle=angles[1],
                   raw_sha=src.SOURCES['C'][2][184],gaps_ms=gaps,
                   prior=max(initial[k] for k in ['joint_ns','imu_ns','mit_ns','cmd_ns']))
    require(summary['prior']<t[0] and summary['corrections']==0,'future')
    return dict(key='C184',t=t[1:],obs=real,model=model,mit=v['mit'][k,12:,1],
                valid=np.ones(len(k),bool),cruise=(t[1:]>=on+1000*MS)&(t[1:]<off)),summary
