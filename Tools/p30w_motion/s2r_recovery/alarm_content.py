"""No permit output. Describe the provenance of the already emitted obstacle warning."""
def evidence(prob,floor,box,alarm):
    if not alarm:return 'other'
    if box is not None:return 'box'
    if prob>.52 and floor==126:return 'global_only'
    return 'partial_floor'

def intervals(values):
    result=[]
    for i,v in enumerate(values):
        if result and result[-1][2]==v:
            result[-1]=(result[-1][0],i,v)
        else:result.append((i,i,v))
    return result

def flags(status):
    reasons={'obstacle':1,'uncertain_person':2,'near_person':4}
    bits=0
    for k in status['alarm_reasons']:
        if k not in reasons:raise ValueError('unexpected reason')
        bits |= reasons[k]
    if bool(bits)!=bool(status['alarm']):raise ValueError('lost alarm')
    return bits

def group(bits,uniform):
    if bits&6:return 'human_review'
    if bits&1:return 'static_uniform_review' if uniform else 'static_pattern_review'
    return 'other'

def verify(seq,cam,pair,view):
    if not (pair['sequence']==seq and pair['camera']==cam==view['camera']
            and pair['sha256']==view['sha256']):raise ValueError('unmatched pair')

def split(segment,proto):
    matches=[s for s in ('train','test','restart') if any(a<=segment<=b for a,b in proto.get(s,[]))]
    if len(matches)>1:raise ValueError('overlap')
    return matches[0] if matches else 'quarantine'

def review(rear_a,front_a,rear_b,front_b):
    initial=bool((rear_a|front_a)&6)
    final=bool((rear_b|front_b)&6)
    reason=('static','first_only','full_only','both')[int(initial)+2*int(final)]
    return rear_a|rear_b,front_a|front_b,reason
