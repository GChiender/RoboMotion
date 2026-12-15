"""Strict simulation-only receipt rules for the fixed public profiles."""
def request(args,allowed):
    result={}
    for item in args:
        site,tag=item.split('=')
        if tag not in ('budget','late','native') or site not in allowed or site in result:
            raise ValueError('choose an eligible simulated site and profile')
        result[site]=tag
    if not result:raise ValueError('no missions')
    return result
def qualify(site,r,stops):
    return (r['site']==site and r['qualified']==r['complete']==r['restarts']=='1' and
        r['reason']=='complete' and r['first_unknown_ms']==r['fault_ms']=='' and
        [(v['site'],v['station'],v['within']) for v in stops]==[(site,k,'1') for k in '123'])
