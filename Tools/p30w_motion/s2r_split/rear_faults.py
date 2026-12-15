"""In-memory counterexamples. All timestamps, thresholds, and alarms remain unchanged."""
import numpy as np
from hashlib import sha256
from io import BytesIO
from PIL import Image
from .rear_guard import summarize

def replacement(data,i,j,n):
    if not (0<=i<=j<len(data) and 1<=n<=j-i+1):raise ValueError('interval')
    return data[i+np.arange(j-i+1)%n].copy()

def keys(frames):
    return [(sha256(a).digest(),sha256(b).digest()) for a,b in frames]

def jpeg(im,q):
    buf=BytesIO()
    Image.fromarray(im).save(buf,'JPEG',quality=q)
    with Image.open(BytesIO(buf.getvalue())) as coded:return np.array(coded)

def challenges(name,frames,records,static):
    # Cases identified by first delivered monitor serial and number of exposures.
    specs=[('same_pose',244,7,0),('held_plateau',244,7,1),
           ('held_motion',125,7,1),('held_later',252,9,1),
           ('two',125,10,2),('three',125,10,3),('four',125,10,4),('eight',125,11,8),
           ('upper',125,8,0),('reencode',125,8,0)]
    signatures=keys(frames)
    natural=summarize(records,signatures)
    # Preserve even a previous alarm. Report the first *new* event within each case.
    for label,first,n,lag in specs:
        a=int(np.flatnonzero(records[:,1]==first)[0])
        stop=a+n
        x=frames[a:stop,1].copy()
        if lag:
            x=replacement(x,0,n-1,lag)
        elif label=='same_pose':
            x=static()
        elif label=='upper':
            x[:,0:40]=x[0,:40]
        elif label=='reencode':
            x=np.stack([jpeg(x[0],q) for q in (61,68,74,79,83,87,91,95)])
        else:raise ValueError('variant')
        altered=signatures.copy()
        for i,im in enumerate(x,a):
            altered[i]=(altered[i][0],sha256(im).digest())
        status=summarize(records,altered)
        fired=[i for i in range(a,stop) if status[i,5] and not status[i-1,5]]
        i=next(iter(fired),None)
        different=[k for k in range(a,stop) if signatures[k]!=altered[k]]
        yield dict(method=name,case=label,serial=first,frames=n,first_ms=int(records[a,0]),
                  already_latched=int(bool(status[a-1,5])),changed=len(different),
                  first_diff_ms=int(records[different[0],0]) if different else None,
                  matches_observer=int(np.array_equal(status,natural)),
                  first_alarm_ms=int(records[i,0]) if i is not None else None,
                  from_first_rx_ms=int(records[i,0]-records[a,0]) if i is not None else None,
                  triplet_motion=int(status[i,1]) if i is not None else None,
                  rear_period=int(status[i,3]) if i is not None else None,
                  final_alarm=int(status[stop-1,5]),end_of_record_alarm=int(status[-1,5]))
