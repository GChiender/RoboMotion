"""Pure offline eligibility experiment. The synthetic bound has no real-world authority."""
import math

ROUND_DEG=math.degrees(.5e-5)
LIMIT=.6


def assess(run,now,stamp,observation,assumption=None):
    result=dict(current=False,both=False,reason='bound_unknown')
    a=assumption
    if not (type(a) is dict and type(run) is str and run and a.get('run')==run and
            a.get('source')=='synthetic_only' and type(a.get('limit_deg')) is float
            and a['limit_deg']==LIMIT and type(now) is int and type(a.get('issued_ms')) is int
            and type(a.get('expires_ms')) is int and 0<=a['issued_ms']<=now<=a['expires_ms']):
        return result
    result['reason']='invalid_observation'
    v=observation
    if not (type(stamp) is int and stamp==now and type(v) is dict and
            type(v.get('age_ms')) is int and 0<=v['age_ms']<=150 and
            all(type(v.get(k)) in (float,int) and math.isfinite(v[k]) and v[k]>=0
                for k in ('estimate_deg','fit_deg','pad_deg'))):
        return result
    if v.get('position') is not True or v.get('heading') is not True:
        return dict(result,reason='prior_veto')
    current=bool(v['estimate_deg']+a['limit_deg']+ROUND_DEG<=5.)
    both=bool(current and v['fit_deg']+v['pad_deg']+a['limit_deg']<=5.)
    return dict(current=current,both=both,reason='within' if current else 'angle_uncertain')
