"""Read exact command packets, native axes and archived SR9 traces for the same board."""
from pathlib import Path
import json,gzip,hashlib
import numpy as np
from s2r_transfer.sessions import SOURCES,BASE,decode,require,match,sha,NAMES
from .ground_math import edges,MS
D=BASE/'P30W_仿真训练'/SOURCES['D'][0]
C=BASE/'P30W_运动采集'/SOURCES['C'][0]
PAD=BASE/'P30W_动作整理'/SOURCES['D'][0]/'主操作段_原频率.npz'
SIM=D/'原厂策略闭环/步态分解01/闭环'
TASK=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_passage/ground'
FILES={'CL2':'原地左转60度_002','CL3':'原地左转60度_003','CR1':'原地右转60度_001','CR2':'原地右转60度_002'}
INPUT=C/'离线仿真/跨场同指令验证_01/输入'
PINS={
 PAD:'3978e0e4ef2d33b19a8e32d244b78d5cfaa6a63dd1c67488b0e8f7a3b0753dcc',
 D/'备份/全场母源.npz':'fe7e07b83c778f34dc595aca6110cf9f634051732aecec8b56cf3f40cf7e87f3',
 D/'原厂策略闭环/跨速接触01/跨速积分/design.json':'9453db545b246ea8c414cec5e59ff889d4ae71cdb0cf187473e01efc5d7cc52a',
 **{INPUT/(FILES[k]+'.npz'):v for k,v in zip(FILES,[
 '5811c50e4e19366bafdf21f9d10297787c90befcb7deff922ff15ebc0d36cb21',
 'd41611bd66713429f8f4943ca5a5ae87665edbc1bdf8f3943e4bd25877a1d9a5',
 '34eab280efec9bb14f716f3c2813b5de27b8cf859a7a2031697a4f2233040fe9',
 '2515bfda5a570768d2b639884ffea2fe3ece884ddc0535944fca2f3b678b8833'])},
 **{SIM/(k+'_sr9.npz'):v for k,v in zip([*FILES,'D1','D2'],[
 'f22faca5293d1a8fc1f2d744fed71da22937397703f2421cb9e25bae6fcb1a7a',
 'ec831baf2df0f385a7017dbb4b5bcd9fc1a42e2d0f50c9c4a121eabd02814a3d',
 '2cc80f92d04d65e23432a8ddef0c2ea42d643defc7b7286cb38a01cb034cd54a',
 'e5c4eec4ed37bde3bbf933ffcf9dfbd5aaff78c3aaa0c2e6c079eb8e19488a35',
 '49f946f5866475414185dc38f98885c70ead60d0ac884f6acc4bf57e619e15ed',
 'be576ffa7566ad503182aae20fd75925d8d09c309f44714f44e09f6fcaf5a7cb'])}}
def source(batch):
    session=BASE/'P30W_运动采集'/SOURCES[batch[0]][0]/'session.json'
    require(sha(session)==SOURCES[batch[0]][2][0] and match(batch,json.loads(session.read_text())),'session')
    p=D/'备份/全场母源.npz' if batch=='D' else INPUT/(FILES[batch]+'.npz')
    require(sha(p)==PINS[p],'archive')
    keys=('joint_names','q','dq','send_ns','raw_imu_send_ns','raw_imu','raw_target_send_ns','raw_target')
    with np.load(p) as z:
        raw={k:z[k] for k in keys}
        require(list(raw['joint_names'])==NAMES,'axis')
        if batch=='D':
            t=z['raw_cmd_send_ns'];u=z['raw_cmd']
            require(sha(PAD)==PINS[PAD],'gamepad')
            with np.load(PAD) as d:
                raw.update(pad_t=d['gamepad_board_ns'],pad=d['gamepad'])
                for k,dest in [('cmd','cmd'),('imu','raw_imu'),('target','raw_target'),('state','send_ns')]:
                    stream=t if k=='cmd' else raw[dest+'_send_ns' if k!='state' else dest]
                    ix=stream.searchsorted(d[k+'_board_ns'])
                    np.testing.assert_array_equal(d[k+'_board_ns'],stream[ix])
                    signal=u if k=='cmd' else raw[dest if k!='state' else 'q']
                    np.testing.assert_array_equal(d[k] if k!='state' else d[k][:,:,0],signal[ix])
        else:
            meta=json.loads(p.with_suffix('.json').read_text())
            require(meta['native_sha256']==PINS[p] and meta['trial']['execution_status']=='aborted','original label')
            pairs=[]
            if batch=='CR2':meta['sha256'][str(C/'raw/000643.jsonl.gz')]='6bd8824972849896260975daf378cad1a17cfba890b2f50a79d79bc395cced02'
            for name,digest in sorted(meta['sha256'].items()):
                fp=Path(name)
                if fp.parent!=C/'raw':continue
                require(fp.resolve()==fp and sha(fp)==digest,'command source')
                with gzip.open(fp,'rb') as f:
                    for b in f:
                        if b'latentos/mc/se2_velocity_command' not in b:continue
                        _,_,topic,wire=json.loads(b)
                        if topic=='latentos/mc/se2_velocity_command':pairs.append(decode('cmd',bytes.fromhex(wire)))
            t=np.array([v[0] for v in pairs])
            u=np.array([v[1] for v in pairs])
    raw.update(cmd_t=t,cmd=u)
    for k in ('send_ns','raw_target_send_ns','raw_imu_send_ns','cmd_t'):
        require(np.all(np.diff(raw[k])>0),'clock')
    raw['pose']=raw['q'].copy()
    raw['pose'][:,3::4]=raw['dq'][:,3::4]
    ix=edges(raw['raw_target'])
    require(len(ix)==(7 if batch=='D' else 1),'edges')
    raw['edges']=raw['raw_target_send_ns'][ix]
    return raw

def labels(raw,key):
    if key.startswith('D'):
        i=3 if key=='D1' else 5
        return dict(zip([key+'L',key+'R'],raw['edges'][i:i+2]))
    return {key:raw['edges'][0]}

def baseline(key,raw):
    p=SIM/(key+'_sr9.npz')
    require(sha(p)==PINS[p],key)
    with np.load(p) as f:z=dict(f)
    j=raw['cmd_t'].searchsorted(z['cmd_t'])
    np.testing.assert_array_equal(z['cmd_t'],raw['cmd_t'][j])
    np.testing.assert_array_equal(z['se2'],raw['cmd'][j])
    return z
