"""Screen native P30W packets in receipt order. Never interpolate or splice a gap."""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'cycles')]
from study import LEG, NS, MS, audit, check_heart, check_imu, dyn, init_time
from cycle import boundaries

FIELDS = dict(joint_names=dyn.JOINTS, target_fields=dyn.TARGET_FIELDS, imu_fields=dyn.IMU_FIELDS)
STREAMS = dict(imu='raw_imu_', state='', target='raw_target_')
ORDER = dict(imu='raw_imu_order', state='state_order', target='raw_target_order')
QUIET = .02
PADDING = 2*NS
HOLD = 5*NS


def validate(w):
    for key,expected in FIELDS.items():
        if not np.array_equal(w[key], expected):
            raise ValueError(key)
    for name, prefix in STREAMS.items():
        t, h, order = (w[k] for k in (prefix+'send_ns', prefix+'mono_ns', ORDER[name]))
        if (not len(t) or any(x.dtype.kind != 'i' or x.shape != (len(t),) for x in (t,h,order))
                or (t<=0).any() or (np.diff(order)<=0).any() or (np.diff(h)<0).any()):
            raise ValueError('invalid receipt sequence: '+name)
    order = np.concatenate([w[k] for k in ORDER.values()])
    host = np.concatenate([w[p+'mono_ns'] for p in STREAMS.values()])
    sequence = order.argsort(kind='stable')
    if (np.diff(order[sequence])<=0).any() or (np.diff(host[sequence])<0).any():
        raise ValueError('global packet order mismatch')
    for k in ('q','dq','tau','state_num','err_num','raw_imu','raw_target'):
        shape = {'raw_imu': (len(w['raw_imu_send_ns']),10),
                 'raw_target': (len(w['raw_target_send_ns']),16,7)}.get(k,(len(w['send_ns']),16))
        if w[k].shape != shape:
            raise ValueError('invalid shape: '+k)


def subset(w, ranges):
    def take(key):
        if key.startswith('raw_imu'):
            return ranges['imu']
        if key.startswith('raw_target'):
            return ranges['target']
        return ranges['state']
    return {k:v if k in FIELDS else v[take(k)] for k,v in w.items()}


def discontinuities(w):
    gaps, resets = [], []
    for name,prefix in STREAMS.items():
        t, h = w[prefix+'send_ns'],w[prefix+'mono_ns']
        dt, dh = np.diff(t),np.diff(h)
        for i in np.flatnonzero((dt<=0)|(dt>dyn.MAX_GAP_NS[name])|(dh>20*MS)):
            record = dict(stream=name, order=int(w[ORDER[name]][i+1]),
                          left_ns=int(t[i]), right_ns=int(t[i+1]), board_ms=float(dt[i]/MS),
                          host_ms=float(dh[i]/MS), left_mono_ns=int(h[i]), right_mono_ns=int(h[i+1]))
            (resets if dt[i]<=0 else gaps).append(record)
    return [sorted(items,key=lambda r:r['order']) for items in (gaps,resets)]


def iter_epochs(w, resets=None):
    if resets is None:
        resets = discontinuities(w)[1]
    splits = [r['order'] for r in resets]
    cuts = {name:[0,*w[key].searchsorted(splits).tolist(),len(w[key])]
            for name,key in ORDER.items()}
    for i in range(len(splits)+1):
        yield subset(w,{name:slice(v[i],v[i+1]) for name,v in cuts.items()})


def slice_group(epoch, row):
    start, stop = row['start_ns'],row['stop_ns']
    return subset(epoch, {n:slice(*epoch[p+'send_ns'].searchsorted([start,stop]))
                          for n,p in STREAMS.items()})


def quiet_run(w, left, right):
    # Count only spans between consecutive quiet samples, with measured
    # endpoints on both streams. Never extend quietness into unseen margins.
    blocked, peak = [], {}
    for name, t, value, limit in (
        ('joint',w['send_ns'],w['dq'],dyn.MAX_GAP_NS['state']),
        ('gyro',w['raw_imu_send_ns'],w['raw_imu'][:,3:6],dyn.MAX_GAP_NS['imu'])):
        lo, hi = t.searchsorted(left), t.searchsorted(right, side='right')
        if hi-lo < 2:
            return 0, {}
        stamps = t[lo:hi]
        x = np.abs(value[lo:hi])
        peak[name] = float(x.max())
        blocked.extend(((left,int(stamps[0])),(int(stamps[-1]),right)))
        moving = (x>QUIET).any(axis=1)
        bad = moving[1:] | moving[:-1] | (np.diff(stamps)>limit)
        blocked.extend(zip(stamps[:-1][bad].tolist(),stamps[1:][bad].tolist()))
    end, best = left,0
    for a,b in sorted(blocked):
        best = max(best,a-end)
        end = max(end,b)
    return max(best,right-end), peak


def inspect_window(w, row, meta):
    a,b,c,d = row['marks']
    start,stop = a-PADDING,d+PADDING
    row.update(start_ns=start,stop_ns=stop,hold_ns=c-b)
    issues=row['issues']
    if c-b<HOLD:
        issues.append('hold_short')
    group=slice_group(w,row)
    for name,prefix in STREAMS.items():
        t=group[prefix+'send_ns']
        if len(t)<2 or t[0]-start>dyn.MAX_GAP_NS[name] or stop-t[-1]>dyn.MAX_GAP_NS[name]:
            issues.append('coverage_'+name)
    if any(len(group[p+'send_ns'])<2 for p in STREAMS.values()):
        return
    if any(not np.isfinite(group[k]).all() for k in ('q','dq','tau','state_num','err_num','raw_imu','raw_target')):
        issues.append('nonfinite')
        return
    row['audit']=audit(group,start,stop-1)
    issues.extend(sorted({'bad_status' if 'axis' in fault else 'gap_'+fault['stream']
                          for fault in row['audit']['issues']}))
    host_start=min(int(group[p+'mono_ns'][0]) for p in STREAMS.values())
    host_end=max(int(group[p+'mono_ns'][-1]) for p in STREAMS.values())+1
    row.update(host_start_ns=host_start,host_stop_ns=host_end)
    if not meta['intervals_known']:
        issues.append('missing_events')
    row['events']=[i for i,e in enumerate(meta['intervals'])
                   if e['topic']!='latentos/mc/se2_velocity_command'
                   and e['start_mono_ns']<host_end
                   and (e['end_mono_ns'] is None or e['end_mono_ns']>host_start)]
    if row['events']:
        issues.append('capture_event')
    imu=group['raw_imu']
    try:
        check_imu(group['raw_imu_send_ns'],imu)
    except ValueError as exc:
        issues.append('imu_invalid')
        row['imu_detail']=str(exc)
    if (abs(np.linalg.norm(imu[:,6:10],axis=1)-1)>.05).any():
        issues.append('quat_invalid')
    t,mit=group['raw_target_send_ns'],group['raw_target']
    try:
        check_heart(mit[:,:,6])
        if (mit[:,:,6]%1!=0).any():
            raise ValueError('fractional heartbeat')
    except ValueError:
        issues.append('mit_sequence')
    for tag, x in [('pre',mit[t<a,:,:6]),('post',mit[t>=d,:,:6])]:
        if (not len(x) or (x!=x[0]).any() or (x[:,:,1:4]!=0).any()
                or not np.array_equal(x[0,:,4],np.tile([5.,5.,5.,2.],4))):
            issues.append(tag+'_drive')
    movement=mit[(t>=a)&(t<d)]
    if (movement[:,:,1:3]!=0).any() or (movement[:,~LEG,3]!=0).any():
        issues.append('unexpected_drive')
    row['quiet_ns'],row['hold_peak_rad_s']=quiet_run(group,b,c)
    if row['quiet_ns']<HOLD:
        issues.append('quiet_short')
    try:
        row['initial_ns']=init_time(group,dict(kind='stand'),a)
    except ValueError:
        issues.append('initial_state')


def inspect_groups(w, meta):
    validate(w)
    gaps,resets=discontinuities(w)
    rows=[]
    for epoch,part in enumerate(iter_epochs(w,resets),1):
        t,mit=part['raw_target_send_ns'],part['raw_target']
        active=(mit[:,LEG,3]!=0).any(axis=1)
        last_stop=None
        if not len(t):
            continue
        for i in np.flatnonzero(active & np.r_[True,~active[:-1]]):
            a=int(t[i])
            row=dict(number=len(rows)+1,epoch=epoch,anchor_ns=a,
                     order=int(part['raw_target_order'][i]),eligible=False,issues=[])
            rows.append(row)
            # A partial plateau ends at the first break, never at a later attempt.
            try:
                row['marks']=boundaries(t,mit,a)
            except ValueError as exc:
                row['issues'].append(str(exc))
                continue
            inspect_window(part,row,meta)
            if last_stop is not None and row['start_ns']<last_stop:
                row['issues'].append('overlap')
            if not row['issues']:
                last_stop=row['stop_ns']
                row['eligible']=True
    return dict(groups=rows,eligible=sum(row['eligible'] for row in rows),gaps=gaps,
                resets=resets,events=meta['intervals'],intervals_known=meta['intervals_known'])
