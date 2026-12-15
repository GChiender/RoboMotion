"""Read-only scoring of hypothetical simulated evidence, with no action or release functions."""
import math,re
from s2r_cycle.dispatch_watch import GPTWatch
from s2r_jointloop.land import wrap

FIELDS=('position','heading','still','clear','link','panel','confirmation')


def fresh(now,stamp,maximum):
    return type(now) is int and type(stamp) is int and 0<=stamp<=now and now-stamp<=maximum


def normal(now,proof):
    return bool(type(proof) is dict and proof.get('label')=='normal' and fresh(now,proof.get('stamp'),500)
                and type(proof.get('digest')) is str and re.fullmatch('[a-f0-9]{64}',proof['digest']))


def confirmed(now,incident,proof,event):
    # Test attestation only. Not authentication and not an approval token.
    return bool(type(event) is dict and type(incident) is str and incident and type(proof) is dict
           and event.get('incident')==incident and event.get('source')=='simulation'
           and event.get('confirmed') is True and fresh(now,event.get('stamp'),500)
           and type(proof.get('stamp')) is int and proof['stamp']<=event['stamp']
           and event.get('exposure')==proof['stamp'] and type(proof.get('digest')) is str
           and event.get('digest')==proof['digest'])


def continuous(now,seq):
    return bool(type(now) is int and isinstance(seq,(list,tuple)) and len(seq)==101 and
           all(isinstance(item,(list,tuple)) and len(item)==2 for item in seq) and
           all(type(t) is int and t==now-2000+20*i and bit is True for i,(t,bit) in enumerate(seq)))


def connected(now,seq):
    if (type(now) is not int or not isinstance(seq,(list,tuple)) or len(seq)!=101 or
            not all(isinstance(item,(list,tuple)) and len(item)==2 for item in seq)):return False
    watch=GPTWatch()
    return all(t==now-2000+20*i and watch.check(t,beat) for i,(t,beat) in enumerate(seq))


def review(flags):
    flags=flags if type(flags) is dict else {}
    rejected=[k for k in FIELDS if flags.get(k) is not True]
    return dict(eligible=not rejected,blocked='|'.join(rejected))


def local(gate,t,goal,curr,prior,frame):
    stamp,*current=curr
    at,*estimate=prior
    geom=gate.check(t,frame,estimate,goal)
    fit=geom['xy_m'] is not None
    good=bool(fit and fresh(t,stamp,20) and at==frame['stamp_ms'])
    near=math.dist(current[:2],goal[:2])
    angle=abs(math.degrees(wrap(current[2]-goal[2])))
    x=bool(good and near<=.08 and geom['prior_delta_m']<=.02 and
           geom['error_m']+geom['position_pad_m']<=.08)
    # When no fit is available the mandatory position gate still denies.
    y=bool(angle<=5. and (not fit or (geom['prior_delta_deg']<=1. and
                   geom['error_deg']+geom['yaw_pad_deg']<=5.)))
    return dict(position=x,heading=y,estimate_mm=1000.*near,estimate_deg=angle,
         fit_deg=geom['error_deg'],pad_deg=geom['yaw_pad_deg'],reason=geom['reason'],
         fit_mm=None if not fit else geom['error_m']*1000.,age_ms=geom['age_ms'],
         raw_angle=bool(fit and geom['error_deg']<=5. and geom['prior_delta_deg']<=1.),
         raw_xy=bool(good and geom['error_m']<=.08 and geom['prior_delta_m']<=.02))
