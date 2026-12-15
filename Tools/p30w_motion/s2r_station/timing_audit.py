"""Historical command chain, native timestamps only."""
import numpy as np
from .timing_math import earlier_leg, pulses, mix, response, transition, bounds, nearest_prior
from .timing_source import MS, NAMES, LIMIT, LIMITS, require


def gaps(name, streams):
    for key, (t, h, _) in streams.items():
        board = np.diff(t) > LIMITS[key]*MS
        host = np.diff(h) > (20 if key in LIMIT else 2*LIMITS[key])*MS
        for k in np.flatnonzero(board | host):
            yield dict(clip=name, topic=key, before_ns=t[k], after_ns=t[k+1],
                       board_ms=(t[k+1]-t[k])/MS, host_ms=(h[k+1]-h[k])/MS,
                       board_gap=int(board[k]), host_gap=int(host[k]))


def frame_counts(name, streams, cameras):
    for cam, (frames, prior) in cameras.items():
        row = dict(clip=name, camera=cam, frames=len(frames))
        flags = np.ones(len(frames),bool)
        both = flags.copy()
        for key in LIMIT:
            t,h,_ = streams[key]
            right = t.searchsorted(frames,side='right')
            inside = (right > 0) & (right < len(t))
            k = np.flatnonzero(inside)
            b = right[k]
            a = b - 1
            valid = inside.copy()
            valid[k] = t[b]-t[a] <= LIMIT[key]*MS
            flags &= valid
            row[key+'_outside'] = int(sum(~inside))
            row[key+'_bracketed'] = int(sum(valid))
            valid[k] &= h[b]-h[a] <= 20*MS
            both &= valid
            if key == 'imu' and len(k):
                nearest = np.where(frames[k]-t[a] <= t[b]-frames[k],t[a],t[b])
                row['imu_nearest_peak_ms'] = np.max(abs(frames[k]-nearest))/MS
                if prior is not None:
                    row['original_nearest_compared'] = int(sum(prior[k] != 0))
                    row['original_nearest_diff'] = int(sum((prior[k] != nearest) & (prior[k] != 0)))
        row.update(three_board=int(sum(flags)),three_host_also=int(sum(both)))
        yield row


def hand(streams):
    t,h,u = streams['cmd']
    p,ph,v = streams['pad']
    z = nearest_prior(t,p,61*MS)
    covered = z >= 0
    np.testing.assert_array_equal(u[covered],v[z[covered]])
    info = dict(covered=int(covered.sum()), outside=int(sum(~covered)),
                peak_age_ms=np.max(t[covered]-p[z[covered]])/MS)
    changes = np.flatnonzero((v[1:] != v[:-1]).any(1))+1
    rows = {}
    for j in changes:
        i = t.searchsorted(p[j])
        require(i > 0 and i < len(t) and z[i] == j and
                np.array_equal(u[i-1], v[j-1]) and np.array_equal(u[i],v[j]), 'candidate value')
        lo,hi = bounds(p[j-1],p[j],t[i-1],t[i])
        edge = 'start' if not np.any(v[j-1]) else 'stop' if not np.any(v[j]) else 'change'
        rows[i] = dict(edge=edge, pad_previous_ns=p[j-1], pad_ns=p[j], se2_previous_ns=t[i-1],
                       se2_ns=t[i], x=u[i,0], y=u[i,1], yaw=u[i,2],
                       first_ms=(t[i]-p[j])/MS, host_ms=(h[i]-ph[j])/MS,
                       sample_lo_ms=lo, sample_hi_ms=hi,
                       sampling_gap=int(p[j]-p[j-1] > 61*MS or t[i]-t[i-1] > 50*MS))
    require(len(rows)==len(changes),'lost change')
    return rows, info


def channels(streams):
    t, h, gyro = streams['imu']
    yield 'gyro', 'imu', t, h, abs(gyro[:,3:6]).max(1)
    t,h,dq = streams['state']
    q = abs(dq)
    yield 'all16', 'state', t,h,q.max(1)
    yield 'wheels', 'state',t,h,q[:,3::4].max(1)
    for j,key in enumerate(NAMES):
        yield key, 'state',t,h,q[:,j]


def observations(name, num, streams, enter, leave, cutoff, se2):
    for key, src, t,h,y in channels(streams):
        for marker in ("se2", "start", "quiet"):
            settling = marker == "quiet"
            if settling and key in NAMES:
                continue
            start = se2 if marker == 'se2' else leave if settling else enter
            end = min(start + (2000 if settling else 300)*MS, cutoff if settling else leave)
            if marker == 'se2':
                end = min(enter + 300*MS, leave)
            end = min(end,t[-1]+1)
            r = response(t,y,start,end,LIMIT[src]*MS,settling)
            a,b = t.searchsorted([start-(0 if settling else 30)*MS,r.get('confirm_ns',end-1)+1])
            host_gap = np.any(np.diff(h[max(a-1,0):b]) > 20*MS)
            yield dict(clip=name, pulse=num, channel=key, edge=marker,
                       reference_ns=start, cutoff_ns=end, host_gap=int(host_gap),
                       before_entry=int(r['confirm_ns'] < enter) if marker=='se2' and 'confirm_ns' in r else '', **r)


def episodes(name, streams, pad):
    tm,_,target = streams['target']
    kd = target[:,3,4]
    require((target[:,3::4,4] == kd[:,None]).all(),'wheel modes')
    t,h,u = streams['cmd']
    spans = pulses(u)
    assigned = {}
    events,feedback = [],[]
    for num,(i,j) in enumerate(spans,1):
        end = t[spans[num][0]] if num < len(spans) else min(tm[-1],t[-1])+1
        result,a,b = transition(t,i,j,end,tm,kd)
        segment = u[i:j]
        r = dict(clip=name, pulse=num, start_ns=t[i], stop_ns=t[j] if j<len(t) else '',
                 cmd_packets=j-i, xy_packets=mix(segment), pairing=result)
        for k,label in enumerate(('x','y','yaw')):
            r[label+'_min'] = segment[:,k].min()
            r[label+'_max'] = segment[:,k].max()
        for label,k in [('start',i),('stop',j)]:
            if k in pad:
                require(pad[k]['edge']==label, 'candidate polarity')
                r['pad_'+label+'_ms'] = pad[k]['first_ms']
        if a is not None:
            assigned[a] = assigned[b] = num
            r.update(enter_ns=tm[a], leave_ns=tm[b])
            r.update(earlier_leg(tm,target,t[i],tm[a]))
            for label,k,m in [('enter',i,a),('leave',j,b)]:
                mid = (tm[m]-t[k])/MS
                lo,hi = bounds(t[k-1],t[k],tm[m-1],tm[m])
                r.update({label+'_ms':mid,label+'_lo_ms':lo,label+'_hi_ms':hi})
            if np.any(np.diff(t[i-1:j+1])>50*MS) or np.any(np.diff(tm[a-1:b+1])>4*MS):
                r['pairing'] = 'board_gap'
            else:
                feedback.extend(observations(name,num,streams,tm[a],tm[b],end,t[i]))
        events.append(r)
    changes = []
    for k in np.flatnonzero(np.diff(kd))+1:
        if kd[k]==5 and kd[k-1]==3:
            require(not target[k,3::4,1].any(), 'exit velocity')
        changes.append(dict(clip=name, previous_ns=tm[k-1], ns=tm[k], old_kd=kd[k-1], kd=kd[k],
                            pulse=assigned.get(k,''), peak_wheel=abs(target[k,3::4,1]).max(),
                            axes_changed=int(np.count_nonzero((target[k,:,:6]!=target[k-1,:,:6]).any(1)))))
    return events, changes, feedback
