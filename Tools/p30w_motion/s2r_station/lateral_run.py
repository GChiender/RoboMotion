"""C-only lateral command reconstruction and one-shot SR9 free predictions."""
import gzip
import json
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

import numpy as np
from s2r_still import real,real_extra
from s2r_still.real import require,sha,MS,fingerprint
from s2r_transfer import sessions as src
from s2r_jointpatrol import turn_sim as sim,turn_score
from s2r_passage.ground_math import span
from s2r_sweep.clock_math import jumps
from s2r_contact.policy_forecast import shape
from .timing_math import pulses
from .lateral_math import causal_grid

HERE=real.ROOT/'unit_tests/task_p30w_s2r_station/lateral'
INDEX=HERE.parent/'timing/正式'
NAMES=('左横移_003','左横移_005','右横移_001','右横移_002')
PINS={'脉冲.csv':'0c9e81b3dbbc3936341c74d81d0622ae80d56c0006958a90b0dbe16c9bf5da0b',
      '响应.csv':'088707d0adda034a11f073fa7f29718d645afa255c79e29923aaebecc4b4860c',
      '摘要.json':'5d3aa3779fcfbb1fb8858486d3cdcc70ac6760ada6f9fb2eb8db6c1b5d758af4'}


def load():
    for k,d in PINS.items():
        require(sha(INDEX/k)==d,k)
    root=real_extra.ROOT/src.SOURCES['C'][0]
    require(sha(root/'session.json')==src.SOURCES['C'][2][0] and sha(src.URDF)==src.SHA,'device')
    digest=json.loads((INDEX/'摘要.json').read_text())['source_sha256']
    source={}
    data={k:[] for k in src.FIELDS}
    for i in [160,161,162,167,168]:
        path=root/'raw'/f'{i:06d}.jsonl.gz'
        rel=str(path.relative_to(src.BASE))
        source[rel]=sha(path)
        require(source[rel]==digest[rel],rel)
        with gzip.open(path) as f:
            for line in f:
                _,_,topic,payload=json.loads(line)
                key=src.TOPICS[topic]
                data[key].append(src.decode(key,bytes.fromhex(payload)))
    return {k:tuple(map(np.array,zip(*v))) for k,v in data.items()},source


def extract(data,row,template,lead=620):
    require(lead in (620,2620),"fixed prefix")
    on,off=map(int,[row['start_ns'],row['stop_ns']])
    r=dict(joint_names=src.NAMES)
    gaps={}
    for k,stamp,name,limit in [('cmd','cmd_t','cmd',50),('target','raw_target_send_ns','raw_target',4),
                             ('state','send_ns','state',4),('imu','raw_imu_send_ns','raw_imu',10)]:
        t,v=data[k]
        ix=span(t,on-(lead+3280)*MS,off+1100*MS,limit*MS)
        r[stamp],r[name]=t[ix],v[ix]
        gaps[k]=float(np.max(np.diff(t[ix]))/MS)
    ct,c=r['cmd_t'],r['cmd']
    mt,m=r['raw_target_send_ns'],r['raw_target']
    r['q'],r['dq']=r['state'][:,:,0],r['state'][:,:,1]
    r['pose']=r['q'].copy()
    r['pose'][:,3::4]=r['dq'][:,3::4]
    (i,j),=pulses(c)
    require(i>0 and j<len(c) and ct[i]==on and ct[j]==off and not c[:,[0,2]].any() and
            (np.sign(c[i:j,1])==(1 if row['clip'].startswith('左') else -1)).all(),'SE2')
    require(jumps(m)==0,'MIT counter')
    # Set date of phase extraction before every allowed opening. Never fit from future MIT.
    t0=real_extra.opening(mt,m,on-lead*MS)[0]
    t=np.arange(causal_grid(t0,on-lead*MS),off+1000*MS,20*MS)
    require(t[0]>=on-lead*MS and t[0]<on-(lead-20)*MS,'phase prefix')
    a=dict(t=t,names=template['names'],params=template['params'],cmd=dict(cmd=c,cmd_board_ns=ct))
    return r,a,gaps


def predict(name,r,a):
    """Replace the unused yaw initializer only. policy_closed.free consumes unaltered XY."""
    transfer=sim.phase.transfer
    original=transfer.Independent
    def initialize(command,*args):
        require(set(command)=={'cmd','cmd_board_ns'} and not command['cmd'][:,[0,2]].any(),'lateral')
        return original(dict(command,cmd=np.zeros_like(command['cmd'])),*args)
    with TemporaryDirectory(dir=HERE) as tmp,patch.object(sim.prior.past,'HERE',Path(tmp)),\
            patch.object(sim,'HERE',Path(tmp)),patch.object(transfer,'Independent',initialize):
        initial=sim.prior.inputs(name,r,a)
        prior=max(initial[k] for k in ('joint_ns','imu_ns','mit_ns','cmd_ns'))
        require(prior<a['t'][0],'future')
        z=sim.integrate(a,initial,'base',None,None)
        require(sim.base.old.LAG==1450 and z['events'].shape==(1,6) and not z['events'][0,4],'SR9')
        times=np.r_[z['tick'][0]+np.arange(-300,0)*10*MS,z['tick']]
        np.testing.assert_array_equal(shape(a['cmd'],times,1450,'sync')[300:],z['shaped'])
        require(np.max(abs(z['shaped'][:,1]))>0 and not z['shaped'][:,[0,2]].any(),'actual command')
        silent=dict(a,cmd=dict(a['cmd'],cmd=np.zeros_like(a['cmd']['cmd'])))
        null=sim.integrate(silent,initial,'base',None,None)
        require(not len(null['events']) and not null['walk'].any() and not null['shaped'].any(),'control')
    return z,prior,null
