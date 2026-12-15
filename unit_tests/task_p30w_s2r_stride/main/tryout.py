from s2r_stride.stride import *
phase.WORK=base.policy_clock.WORK=HERE
d=HERE/'试跑';d.mkdir(exist_ok=True)
for keys in (CHECK,DEV):
 for k,raw,a,_ in free.source(keys):
    print(reference(k,raw,a),flush=True)
    for q in (LEADS if k=='D12' else [0]):
        p,t,meta=seed_plan(k,raw,a,q)
        print(meta,flush=True)
        if k in ['CL2','D12'] and q in (0,1750):
            for i in [0,7]:run((d,k,a,p,t,q,i,(0.,0.)))
