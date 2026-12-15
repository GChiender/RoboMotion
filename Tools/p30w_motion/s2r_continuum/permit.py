"""Only interpret past simulation receipts. This module has no motion output."""
def classify(approved,pending,images):
    if not (type(pending)==type(images)==int and pending in (0,1) and 0<=pending<=images<=3 and
            all(type(v)==int and 1<=v<=images-pending for v in approved) and approved==sorted(set(approved))):
        raise ValueError('station status conflict')
    return (list(approved),[x for x in range(1,images+1) if x not in approved],list(range(images+1,4)))
def duration(lengths):
    if any(type(v)!=int or v<=0 for v in lengths):raise ValueError('invalid episode')
    return sum(lengths)+max(0,len(lengths)-1)*3200
def screen_clock(summary,lengths,minutes,limit):
    if not all(type(x)==int and x>0 for x in (minutes,limit)):raise ValueError('time limit')
    total=duration(lengths)
    reasons=[]
    if summary['pairs']!=8074:reasons.append('incomplete')
    if summary['late']:reasons.append('expired')
    if any(summary[k] for k in ['changes','diff_crop','flags']):reasons.append('difference')
    if total>minutes*60000:reasons.append('budget')
    if total>limit:reasons.append('coverage')
    return reasons
