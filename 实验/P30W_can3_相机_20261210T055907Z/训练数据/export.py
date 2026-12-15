#!/usr/bin/env python3
"""Convert one P30W decoded.jsonl.gz recording into one offline, causal NPZ."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

NAMES = [f'{leg}_{part}_joint' for leg in ('FL','RL','FR','RR')
         for part in ('hip','thigh','calf','foot')]
STATE = ('position','velocity','effort','motor_temp','pcb_temp','state_num','err_num','heart')
TARGET = ('position','velocity','effort','stiffness','damping','max_effort','heart')
TOPICS = {'latentos/joint_state':'state', 'latentos/joint_command_mit':'target',
          'latentos/imu':'imu', 'latentos/mc/se2_velocity_command':'cmd'}
SHAPE = {'state':(16,8), 'target':(16,7), 'imu':(10,), 'cmd':(3,)}
# These are offline age filters, not controller timeout values.
AGE_MS = {'target':4, 'imu':10, 'cmd':100}


def values(key, x):
    if key == 'imu':
        return [x[f][c] for f,axes in [('acceleration','xyz'), ('angular_velocity','xyz'),
                                        ('quaternion','xyzw')] for c in axes]
    if key == 'cmd':
        return [x['x'], x['y'], x['yaw']]
    names = x['joint_name']
    fields = STATE if key == 'state' else TARGET
    if (x['joint_num'] != 16 or len(names) != 16 or set(names) != set(NAMES)
            or any(len(x[f]) != 16 for f in fields)):
        raise ValueError('Expected 16 unique P30W joint names and 16 values per field')
    return [[x[f][i] for f in fields] for i in map(names.index, NAMES)]


def unpack(rows, key):
    times = np.asarray([r[:4] for r in rows], dtype=np.int64).reshape(-1, 4)
    if len(times) and (np.any(np.diff(times[:,0]) <= 0) or np.any(np.diff(times[:,2]) < 0)):
        raise ValueError(f'{key} time repeated or regressed. Split or verify the source recording.')
    data = np.asarray([r[4] for r in rows],dtype=np.float64).reshape(-1,*SHAPE[key])
    if not np.isfinite(data).all():
        raise ValueError(f'{key} has non-finite measurements')
    return times, data


def align(anchor, source, limit_ns):
    # Require both the device timestamp and the local reception order to be causal.
    idx = np.minimum.reduce([np.searchsorted(source[:,j],anchor[:,j],side='right')-1
                             for j in (0,2,3)])
    age = np.full(len(idx),-1,dtype=np.int64)
    ready = idx>=0
    age[ready] = anchor[ready,0]-source[idx[ready],0]
    return idx, age, ready & (age<=limit_ns)


def convert(path):
    streams = {key:[] for key in TOPICS.values()}
    with gzip.open(path,'rb') as lines:
        for num, line in enumerate(lines):
            rx,mono,topic,x = json.loads(line)
            if topic not in TOPICS:
                continue
            key = TOPICS[topic]
            if x['schema_version'] != 1:
                raise ValueError(f'Unsupported schema on {topic}')
            streams[key].append((x['send_time_ns'],rx,mono,num,values(key,x)))
    if not streams['state']:
        raise ValueError('No latentos/joint_state frames')
    t, state = unpack(streams['state'],'state')
    out = dict(joint_names=np.array(NAMES), target_fields=np.array(TARGET),
               imu_fields=np.array('ax ay az wx wy wz qx qy qz qw'.split()),
               cmd_fields=np.array(['vx','vy','yaw_rate']),
               send_ns=t[:,0], rx_ns=t[:,1], mono_ns=t[:,2],
               sequence_start=np.r_[True,np.diff(t[:,0])>4_000_000])
    for i,k in enumerate(('q','dq','tau',*STATE[3:])):
        out[k] = state[:,:,i]
        if k in ('state_num','err_num','heart'):
            if not np.array_equal(out[k],out[k].astype(np.int64)):
                raise ValueError(f'Invalid integer in {k}')
            out[k] = out[k].astype(np.int64)
    for key,ms in AGE_MS.items():
        times, raw = unpack(streams[key],key)
        out['raw_'+key] = raw
        for i,suffix in enumerate(('send_ns','rx_ns','mono_ns')):
            out[f'raw_{key}_{suffix}'] = times[:,i]
        limit = ms*1_000_000
        idx,age,valid = align(t,times,limit)
        out[key+'_index'],out[key+'_age_ns'],out[key+'_valid'] = idx,age,valid
        out[key+'_max_age_ns'] = np.int64(limit)
        out[key] = np.full((len(t),*SHAPE[key]),np.nan)
        out[key][valid] = raw[idx[valid]]
    out['all_valid'] = out['target_valid'] & out['imu_valid'] & out['cmd_valid']
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path, help='one decoded.jsonl.gz file')
    parser.add_argument('output', type=Path, help='new NPZ path, one per recording')
    args = parser.parse_args()
    if args.output.suffix!='.npz':
        parser.error('output must end with .npz')
    out = convert(args.source)
    digest = hashlib.sha256()
    with args.source.open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):
            digest.update(block)
    out['source_sha256'] = np.array(digest.hexdigest())
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f:
        np.savez_compressed(f,**out)
    print(args.output, len(out['q']), 'states', int(out['all_valid'].sum()), 'fully aligned',
          {k:[len(out['raw_'+k]),int(out[k+'_valid'].sum())] for k in AGE_MS}, digest.hexdigest())


if __name__=='__main__':
    main()
