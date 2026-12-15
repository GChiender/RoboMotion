"""Audit the 4 ms test on archived edge pairs, no re-training."""
from audit import BATCH,HERE,db,checked,encoded,regular,sys
def bounded(a,b,c,d,delta,lo,hi,passed):
    if delta is None:
        checked(lo is None and hi is None and passed is None,'ambiguous missing')
        return 'unpaired'
    checked(a<=b and c<=d and abs(delta-(b-d))<1e-7 and abs(lo-(a-d))<1e-7 and abs(hi-(b-c))<1e-7,'bad intervals')
    decision=lo>=-4 and hi<=4
    checked(str(decision)==passed,'stored result mismatch')
    return 'inside' if decision else 'outside'

def run(mode):
    query="""select scene,model,start,joint,actual_status,sim_status,actual_lower_ms,actual_delay_ms,sim_lower_ms,sim_delay_ms,
             delta_ms,low_ms,high_ms,whole_ok,matched_actual_lower_ms,matched_actual_delay_ms,matched_sim_lower_ms,
             matched_sim_delay_ms,matched_delta_ms,matched_low_ms,matched_high_ms,matched_whole_ok
             from clock_pairs where scene in ('C160_walk','C396_walk') and start in (1000,2000) order by scene,joint,start,model"""
    data=[]
    with db(BATCH/'巡检.sqlite3') as c:
        for scene,model,start,joint,actual_status,sim_status,*vals in c.execute(query):
            r=dict(scene=scene,joint=joint,start_ms=start,model=model,real_status=actual_status,sim_status=sim_status)
            for offset,prefix in [(0,''),(8,'shared_')]:
                raw=vals[offset:offset+8]
                result=bounded(*raw)
                for k,v in zip(('real_lower_ms','real_upper_ms','sim_lower_ms','sim_upper_ms','delta_ms','low_ms','high_ms'),raw):
                    r[prefix+k]=f'{v:.6f}' if v is not None else ''
                r[prefix+'interval']=result
            data.append(r)
    checked(mode in ('make','verify') and len(data)==192,'count')
    raw=encoded(data)
    path=HERE/'正式'/'步态时延复核.csv'
    if mode=='make':
        with path.open('xb') as f:f.write(raw)
    checked(regular(path).read_bytes()==raw,'drift')
    for model in ['factory','sr9','common5']:
        for start in [1000,2000]:
            rows=[r for r in data if r['model']==model and r['start_ms']==start]
            print(model,start,[sum(r[k]!='unpaired' for r in rows) for k in ('interval','shared_interval')],
                  [sum(r[k]=='inside' for r in rows) for k in ('interval','shared_interval')])
if __name__=='__main__':
    run(sys.argv[1])
