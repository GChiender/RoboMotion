"""Rebuild the two paired studies with independent observation-level checks."""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from .evidence import HERE,G,ROUTES,ROOT,SITES,MODES,EVENTS,load,sha,bank,matrix,spec,plan,require,pair,trace,check_stop,csv_out
from .rooms import write
from s2r_crossing.grade import read

OUT=HERE/'复核'

def navigation(out,n):
    b=bank()
    line,extra=(matrix(HERE/key,plan(key)) for key in ROUTES)
    payload=[(s,m,line[s],extra[s]) for s,m in b['maps'].items()]
    data=[];windows=[];pairs=[]
    with ProcessPoolExecutor(n) as pool:
        for (r,x,y),(s,m,a,c) in zip(pool.map(pair,payload),payload,strict=True):
            pairs.append(r);windows.extend([x,y])
            data.append(dict(layout=m,pair=r,stops=[x,y],
                runs=[trace(HERE/k,row[0]) for k,row in zip(ROUTES,[a,c],strict=True)]))
    require(len(windows)==64,'missing trials')
    csv_out(out/'配对.csv',pairs)
    csv_out(out/'检查.csv',windows)
    csv_out(out/'地图.csv',b['table'])
    write(out/'路线.json',data)
    print('MATCH pairs',len(pairs),sum(r['before'] for r in pairs),sum(r['after'] for r in pairs),
        'depth',sum(r['rechecked'] for r in windows),'RGB',sum(r['identical_frames'] for r in pairs))

def group(params):
    mode,event=params
    dest=ROOT/event/mode
    by_id=matrix(dest,spec(mode,event))
    out=[]
    for s,item in by_id.items():
        audit,shots=check_stop(dest,s,item,event,mode)
        r=item[0]
        z=dict(r)
        for k in ('source',):z[k]='接点/'+event+'/'+mode+'/'+r[k]
        z['event']=event
        z.update(contact_sha=audit['digest'])
        out.append((z,audit,shots))
    return out

def contacts(out,n):
    rows=[];audits=[];frames=[]
    schedule=[(m,e) for e in EVENTS for m in MODES]
    with ProcessPoolExecutor(n) as pool:
        for trial in pool.map(group,schedule):
            for r,action,shots in trial:
                rows.append(r);audits.append(action);frames+=shots
    pairs=[]
    for e in EVENTS:
        for s in SITES:
            a,b=(next(x for x in rows if (x['site'],x['event'],x['provider'])==(s,e,m)) for m in MODES)
            reasons=[r['reason'] for r in (a,b)]
            pics=[[z['photo'] for z in frames if (z['site'],z['event'],z['provider'])==(s,e,m)] for m in MODES]
            pairs.append(dict(event=e,site=s,hybrid_path=a['source'],gpt_path=b['source'],hybrid_reason=reasons[0],
               gpt_reason=reasons[1],same_plan=int(a['route']==b['route']),same_state=int(a['trace']==b['trace']),
               same_images=int(a['rgb']==b['rgb']),same_panel=int(pics[0]==pics[1]),
               same_status=int(a['outcome']==b['outcome'] and reasons[0]==reasons[1] and a['signed']==b['signed'])))
    require(len(audits)==32 and len(rows)==32 and len(pairs)==16,'contact count')
    csv_out(out/'接点运行.csv',rows)
    csv_out(out/'逐站接点.csv',frames)
    csv_out(out/'逐项签收.csv',audits)
    csv_out(out/'架构配对.csv',pairs)
    print('MATCH gate',len(rows),len(frames),sum(x['stopped'] for x in audits),sum(x['alarm_signed'] for x in audits))

if __name__=='__main__':
    stage=sys.argv[1];d=Path(sys.argv[2])
    d.mkdir(exist_ok=True)
    if stage in ('nav','all'):navigation(d,int(sys.argv[3]))
    if stage in ('gate','all'):contacts(d,int(sys.argv[3]))
