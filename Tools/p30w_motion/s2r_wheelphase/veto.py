"""Dispatch receives only released observations. World changes belong to the simulator."""
def trigger(t,row):
    case=row['case']
    start,first,onset,seen,stop=[int(row[x]) for x in ['commit_ms','move_ms','onset_ms','capture_ms','stop_ms']]
    if (case not in ('blind','moving','occlusion','close') or row['reason']!=('unknown' if case=='occlusion' else 'occupied')
        or t%20 or seen%20 or start%20 or not 0<=seen-onset<20 or stop-seen!=20 or stop<=start
        or (case=='blind' and not (first==-1 and seen==start))
        or (case!='blind' and not (start<=first<onset))):raise ValueError('timing')
    return row['reason'] if t>=stop else ''
