"""A normal picture cannot be consumed after geometric arrival fails."""
from s2r_earlystop.grade import load,sha,require,fixtures,json,Image,hashlib

def audit_panel(row,path,doc):
    f=path.parent.parent
    log=[json.loads(line) for line in (f/'panel.jsonl').read_text().splitlines()]
    require(log[0]==dict(kind='started',version=1),'start record')
    done={r['id']:r for r in doc['replies'] if r['accepted']}
    name=row['batch'];s=row['site']
    program=fixtures.source(s,name)
    camera=fixtures.Reader(name.startswith('guard_'))
    checks=doc['checks'];require(1<=len(checks)<=3,'no views')
    entries=[]
    pos=1
    for c,meta,im in zip(checks,program,fixtures.frames(program)):
        i=meta['n'];aid=c['action_id'];p=path.parent/('station%d.png'%i)
        with Image.open(p) as actual:
            require(actual.mode=='RGB' and actual.size==im.size and actual.tobytes()==im.tobytes(),'pixels')
            vote=camera.vote(actual)
        require(c['station']==i and c['expected']==meta['expected'] and c['predicted']==vote and
                c['variant']==meta['variant'] and c['fixture_seed']==meta['seed'],'panel identity')
        tag=log[pos];pos+=1
        require(tag['action']==aid and tag['ms']==c['ms'] and tag['step']==int(aid.split(':')[-1]),'binding')
        if vote=='normal' and aid not in done:
            require(i==len(checks) and row['reason']!= 'complete' and tag['kind']=='normal' and
                all(v['ms']<c['ms'] for v in done.values()) and
                any(e['ms']>=c['ms'] and e['status']=='REVIEW' and not e['permit'] for e in doc['events']),
                'unconsumed picture without review')
        elif vote=='normal':
            require(tag['kind']=='normal' and aid in done,'no approval')
            k=log[pos];pos+=1
            require(k['kind']=='consumed' and k['action']==aid and k['step']==tag['step'] and
                done[aid]['ms']==k['ms'] and 0<=k['ms']-c['ms']<=3000,'wrong receipt')
        else:
            why='panel_alarm' if vote=='alarm' else 'panel_unreadable'
            require(tag['kind']=='review' and tag['reason']==why==row['reason'] and aid not in done and i==len(checks),'rejection')
            require(all(z['ms']<c['ms'] for z in done.values()),'approval after rejection')
        entries.append(dict(batch=name,site=s,station=i,variant=meta['variant'],truth=meta['expected'],vote=vote,
             time_ms=c['ms'],accepted=int(aid in done),alarm_signed=int(aid in done and meta['expected']=='alarm'),
             normal_blocked=int(aid not in done and meta['expected']=='normal' and vote!='normal'),
             pending=int(aid not in done and vote=='normal'),seed=meta['seed'],trace=row['trace'],
             image=sha(p),pixels=hashlib.sha256(im.tobytes()).hexdigest(),action=aid))
    require(pos==len(log) and len(list(path.parent.glob('station*.png')))==len(entries),'panel count')
    return entries

