"""Dispatch gate for synthetic station rounds. No hardware client."""
def accepted(event,checks,replies,n,still):
    try:
        if not (still is True and event['complete'] is True and event['status']=='COMPLETED'
            and event['action']['skill']=='return_home' and event['done'] is True
            and event['stop'] is True and event['proof']=='fresh' and event['permit'] is False
            and event['local_fault'] is None and event['current_clear'] is True
            and 0<=event['em']<=.08 and 0<=event['ed']<=5
            and len(checks)==3 and len(replies)==n and n>=4
            and [v['index'] for v in replies]==list(range(n))
            and all(v['accepted'] is True and type(v['ms']) is int and v['id'] for v in replies)
            and all(b['ms']>a['ms'] for a,b in zip(replies,replies[1:]))
            and replies[-1]['ms']==event['ms']):return False
        acks={v['id']:v['ms'] for v in replies}
        previous=-1
        if len(acks)!=n:return False
        for i,c in enumerate(checks,1):
            ack=acks[c['action_id']]
            if not (c['station']==i and c['predicted']=='normal' and previous<c['ms'] and
                    ack<event['ms'] and 1320<=ack-c['ms']<=1500):return False
            previous=ack
        return True
    except (KeyError,TypeError,IndexError):return False
