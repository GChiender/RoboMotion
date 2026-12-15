"""Count only confirmed visits. Never turn a pending capture into a visit."""
def confirmed(items,checks,shaft,replies,fault):
    n=len(shaft)
    if len(items) not in (n,n+1) or len(items)!=len(checks) or len(items)>3:
        raise ValueError('missing visit')
    for i,(item,snap) in enumerate(zip(items,checks,strict=True)):
        when=item['captured']
        if not (item['slot']==snap['station']==i+1 and item['action']==snap['action_id'] and when==snap['ms']):
            raise ValueError('wrong capture')
        if i<n:
            if not (item['allow'] is True and item['reason']=='matched' and when<=item['decision']
                    and (fault is None or item['decision']<fault)):
                raise ValueError('wrong decision')
        elif not (fault is not None and when<=fault and item['decision']==when and
                  item['reason']=='pending' and item['allow'] is False and
                  not any(r['id']==item['action'] for r in replies)):
            raise ValueError('invalid pending capture')
    return n
