#!/usr/bin/env python3
"""Convert one LatentOS JointStateData v1 log to NPZ without unpacking other members."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import numpy as np

NAMES = [f'{leg}_{part}_joint' for leg in ('FL','RL','FR','RR')
         for part in ('hip','thigh','calf','foot')]
FIELDS = {'position':'q','velocity':'dq','effort':'tau','motor_temp':'motor_temp',
          'pcb_temp':'pcb_temp','state_num':'state_num','err_num':'err_num','heart':'heart'}


def read_one(path, member):
    if not member:
        if path.suffix != '.log':
            raise ValueError('A tar.zst source requires --member')
        return path.read_bytes()
    if not path.name.endswith('.tar.zst') or not member.endswith('.log'):
        raise ValueError('Expected a .tar.zst archive and a single .log member')
    zstd = shutil.which('zstd') or 'zstd'
    return subprocess.check_output(['tar','--use-compress-program='+zstd, '--occurrence=1',
                                    '-xOf', str(path.resolve()), '--', member])


def convert(data):
    lines = data.splitlines()
    if not lines or lines[0] != b'# latentos-log-recorder v1':
        raise ValueError('Expected a LatentOS recorder v1 log')
    rows = {k:[] for k in ('record_ns','send_ns',*FIELDS.values())}
    for line_no,line in enumerate(lines[1:],2):
        if not line.strip():
            continue
        try:
            parts = dict(item.split('=',1) for item in line.decode().split())
            if (parts['topic']!='"latentos/joint_state"' or parts['type']!='"latentos.codec.JointStateData"'
                    or parts['data.schema_version']!='1' or parts['data.joint_num']!='16'):
                raise ValueError('Expected JointStateData v1 with 16 joints')
            names = json.loads(parts['data.joint_name'])
            if len(names)!=16 or set(names)!=set(NAMES):
                raise ValueError('Expected 16 unique P30W names')
            ids = [names.index(name) for name in NAMES]
            rows['record_ns'].append(int(parts['record_time_ns']))
            rows['send_ns'].append(int(parts['data.send_time_ns']))
            for src,dest in FIELDS.items():
                values = json.loads(parts['data.'+src])
                if len(values)!=16:
                    raise ValueError(f'Expected 16 values in {src}')
                rows[dest].append([values[i] for i in ids])
        except (KeyError,ValueError,TypeError) as exc:
            raise ValueError(f'Invalid log line {line_no}: {exc}') from exc
    if not rows['send_ns']:
        raise ValueError('No joint frames')
    out = {k:np.asarray(v) for k,v in rows.items()}
    for k,v in out.items():
        if v.dtype.kind not in 'iuf' or not np.isfinite(v).all():
            raise ValueError(f'Bad numeric field {k}')
    for k in ('send_ns','record_ns'):
        out[k] = np.asarray(rows[k],dtype=np.int64)
    gap = np.diff(out['send_ns'])
    out['sequence_start'] = np.r_[True,(gap<=0)|(gap>4_000_000)]
    out['joint_names'] = np.asarray(NAMES)
    out['source_sha256'] = np.asarray(hashlib.sha256(data).hexdigest())
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--member',help='exact name of one .log member in a .tar.zst archive')
    args = p.parse_args()
    if args.output.suffix != '.npz':
        p.error('output must end in .npz')
    result = convert(read_one(args.source,args.member))
    with args.output.open('xb') as f:
        np.savez_compressed(f,**result)
    print(args.output, 'frames', len(result['send_ns']), 'sequences', int(result['sequence_start'].sum()))
    for key in ('send_ns','record_ns'):
        print(key, int(result[key][0]), int(result[key][-1]))
    print('sha256',result['source_sha256'])
