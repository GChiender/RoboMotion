"""Load a trusted local P30W export into the PostgreSQL database selected by PG*."""
import argparse
import hashlib
import io
from pathlib import Path
import re

import numpy as np

NAMES = {f'{leg}_{part}_joint' for leg in ('FL','RL','FR','RR')
         for part in ('hip','thigh','calf','foot')}
JOINT_FIELDS = ('q','dq','tau','motor_temp','pcb_temp','state_num','err_num','heart')
ALIGNED = {
    'imu': ('ax ay az wx wy wz qx qy qz qw', (10,)),
    'cmd': ('vx vy yaw_rate', (3,)),
    'target': ('position velocity effort stiffness damping max_effort heart', (16,7)),
}
KINDS = ('unspecified','stationary','motion')


def _read(path):
    blob = Path(path).read_bytes()
    return np.load(io.BytesIO(blob), allow_pickle=False), hashlib.sha256(blob).hexdigest()


def _field(z, key, shape, kind):
    if key not in z:
        raise ValueError(f'Missing {key}')
    a = z[key]
    if a.shape != shape or a.dtype.kind not in kind:
        raise ValueError(f'Unexpected {key}: {a.shape} {a.dtype}')
    return a


def _times(z, key, n, *, ordered=False):
    t = _field(z, key, (n,), 'i')
    if t.dtype.itemsize != 8 or (t <= 0).any() or (ordered and (t[1:] <= t[:-1]).any()):
        raise ValueError(f'Invalid nanosecond timestamps in {key}')
    return t


def load_data(path, mask=None):
    z, sha = _read(path)
    with z:
        if 'send_ns' not in z or z['send_ns'].ndim != 1 or not len(z['send_ns']):
            raise ValueError('Nonempty send_ns required')
        n = len(z['send_ns'])
        names = _field(z,'joint_names',(16,),'U').tolist()
        if set(names) != NAMES:
            raise ValueError('Expected the 16 distinct P30W joint names')
        d = dict(sha256=sha, mask_sha256=None, joint_names=names,
                 send_ns=_times(z,'send_ns',n,ordered=True),
                 sequence_start=_field(z,'sequence_start',(n,),'b'))
        if not d['sequence_start'][0]:
            raise ValueError('First joint must start a sequence')
        for k in JOINT_FIELDS:
            integer = k in ('state_num','err_num','heart')
            v = _field(z,k,(n,16),'i' if integer else 'if')
            if not np.isfinite(v).all() or (integer and (v.min() < -2**31 or v.max() >= 2**31)):
                raise ValueError(f'Invalid {k}')
            d[k] = v if integer else v.astype(float,copy=False)
        if 'rx_ns' in z:
            d['rx_ns'] = _times(z,'rx_ns',n)
        if any(k in z for k in (*ALIGNED,'raw_imu','raw_imu_send_ns','all_valid')):
            if 'rx_ns' not in d or 'raw_imu' not in z or z['raw_imu'].ndim != 2:
                raise ValueError('Incomplete aligned recording')
            count = len(z['raw_imu'])
            d['raw_imu'] = _field(z,'raw_imu',(count,10),'f')
            if not np.isfinite(d['raw_imu']).all():
                raise ValueError('Nonfinite raw IMU')
            d['raw_imu_send_ns'] = _times(z,'raw_imu_send_ns',count,ordered=True)
            d['raw_imu_rx_ns'] = _times(z,'raw_imu_rx_ns',count)
            d['all_valid'] = _field(z,'all_valid',(n,),'b')
            good = np.ones(n,bool)
            for k,(columns,shape) in ALIGNED.items():
                expected = columns.split()
                if _field(z,k+'_fields',(len(expected),),'U').tolist() != expected:
                    raise ValueError(f'Unexpected {k} field order')
                v = _field(z,k,(n,*shape),'f')
                valid = _field(z,k+'_valid',(n,),'b')
                if not np.isfinite(v[valid]).all() or not np.isnan(v[~valid]).all():
                    raise ValueError(f'Invalid {k} values for validity mask')
                good &= valid
                d[k],d[k+'_valid'] = v,valid
            if not np.array_equal(good,d['all_valid']):
                raise ValueError('Inconsistent all_valid')
    if mask is not None:
        m,d['mask_sha256'] = _read(mask)
        with m:
            if not np.array_equal(_times(m,'send_ns',n),d['send_ns']):
                raise ValueError('Mask timestamps do not match recording')
            keep = d['keep'] = _field(m,'keep',(n,),'b')
            start = d['start'] = _field(m,'start',(n,),'b')
            required = keep & (d['sequence_start'] | np.r_[True,~keep[:-1]])
            if (start & ~keep).any() or (required & ~start).any() or ('all_valid' in d and (keep & ~d['all_valid']).any()):
                raise ValueError('Inconsistent mask boundaries or validity')
    return d


def _copy(cur, run, d):
    with cur.copy("""COPY joints (run_id,send_ns,rx_ns,q,dq,tau,motor_temp,pcb_temp,
                      state_num,err_num,heart,sequence_start,keep,segment_start,all_valid,
                      imu,cmd,target) FROM STDIN (FORMAT BINARY)""") as writer:
        writer.set_types(['text','int8','int8'] + ['float8[]']*5 + ['int4[]']*3 +
                         ['bool']*4 + ['float8[]']*3)
        for i,t in enumerate(d['send_ns']):
            values = [d[k][i].tolist() for k in JOINT_FIELDS]
            flags = [bool(d[k][i]) if k in d else None for k in ('sequence_start','keep','start','all_valid')]
            aligned = [d[k][i].tolist() if k in d and d[k+'_valid'][i] else None for k in ALIGNED]
            writer.write_row((run,int(t),int(d['rx_ns'][i]) if 'rx_ns' in d else None,
                              *values,*flags,*aligned))
    if 'raw_imu' in d:
        with cur.copy('COPY imu (run_id,send_ns,rx_ns,values_imu) FROM STDIN (FORMAT BINARY)') as writer:
            writer.set_types(['text','int8','int8','float8[]'])
            for t,r,v in zip(d['raw_imu_send_ns'],d['raw_imu_rx_ns'],d['raw_imu']):
                writer.write_row((run,int(t),int(r),v.tolist()))


def ingest(conn, run_id, path, *, device, kind='unspecified', mask=None):
    if not re.fullmatch('[a-z0-9_-]{1,64}',run_id) or not device.strip() or kind not in KINDS:
        raise ValueError('Invalid run id, device or kind')
    d = load_data(path,mask)
    t = d['send_ns']
    identity = (run_id,device,kind,d['sha256'],d['mask_sha256'])
    with conn.transaction(), conn.cursor() as cur:
        cur.execute("""INSERT INTO runs
            (id,device,kind,sha256,mask_sha256,joint_names,start_ns,end_ns,joint_count,imu_count,kept_count)
            VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING id""",
            (*identity,d['joint_names'],int(t[0]),int(t[-1]),len(t),len(d.get('raw_imu',())),
             int(d['keep'].sum()) if 'keep' in d else None))
        if cur.fetchone() is None:
            cur.execute("""SELECT 1 FROM runs WHERE id=%s AND device=%s AND kind=%s
                        AND sha256=%s AND mask_sha256 IS NOT DISTINCT FROM %s""",identity)
            if cur.fetchone() is not None:
                return False
            raise ValueError('Run ID or file digest already registered with different metadata')
        _copy(cur, run_id, d)
    return True


def main():
    import psycopg
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('id')
    parser.add_argument('file',type=Path)
    parser.add_argument('--device',required=True)
    parser.add_argument('--kind',choices=KINDS,default='unspecified')
    parser.add_argument('--mask',type=Path)
    a = parser.parse_args()
    with psycopg.connect() as conn:
        added = ingest(conn,a.id,a.file,device=a.device,kind=a.kind,mask=a.mask)
    print(a.id,'imported' if added else 'already imported')


if __name__ == '__main__':
    main()
