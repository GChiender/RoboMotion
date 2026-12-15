"""Window of a simulated two-sample contact. This returns no permission to move."""
FIRST=1300+20
LAST=1300+200

def stage(t,action,station,checks):
    if (not checks or type(checks[-1]) is not dict or type(t) is not int or
        type(action) is not str or not action or type(station) is not int or station not in (1,2,3)):
        return 'review'
    item=checks[-1]
    stamp=item.get('ms')
    if (type(stamp) is not int or not 0<=stamp<=t or item.get('action_id')!=action
        or type(item.get('station')) is not int or item['station']!=station or t-stamp>LAST):
        return 'review'
    return 'wait' if t-stamp<FIRST else 'due'
