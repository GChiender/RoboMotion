"""Verify absolute 20 ms tick using deadline and observation formulations; track all integer-ms phases."""

def audit(row):
    from s2r_interleave.clock import judge,MS
    from s2r_isolation.trace import phase
    t,u=row['previous_ns'],row['commit_ns']
    expiry,late=judge(t,u)
    if (expiry,int(late),expiry-u)!=(row['deadline_ns'],row['late'],row['slack_ns']):
        raise ValueError('control latency or slack')
    bad=[i for i in range(20) if judge(t,u,i*MS)[1]]
    if bad!=phase(t,u):raise ValueError('tick formulation')
    return len(bad),sum(1<<i for i in bad)

def series(segment,pairs):
    for i in range(20):
        result=dict(segment=segment,phase_ms=i,pairs=len(pairs))
        for arm in ('base','early'):
            expired=[r['seq'] for r in pairs if r[arm+'_phase_bits']&(1<<i)]
            result[arm+'_late']=len(expired)
            result[arm+'_first']=expired[0] if expired else None
        yield result
