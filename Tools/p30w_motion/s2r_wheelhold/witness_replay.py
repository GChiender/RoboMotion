"""Archived image and contact replay. The detector sees no fixture identifiers."""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import sys,json
from PIL import Image
from s2r_foresight.panel import Contact,Ticket
from s2r_station import agent,contact as c,evidence as e
from . import witness as test,witness_plant as plant
from .witness_scene import require,load,sha,origin,HERE

def digest(x):
    return sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()

def archived(site,item):
    r,v,p,_,entry,folder=item
    z=folder/(site+'-contact.json')
    require(sha(z)==entry['contact'],'contacts')
    receipt=load(z)['decisions']
    seen=[]
    for packet,station in zip(receipt,v,strict=True):
        path=p.with_name('station'+station['station']+'.png')
        with Image.open(path) as image:
            require(sha256(image.tobytes()).hexdigest()==packet['pixels'],'camera')
            frame=image.copy()
        seen.append(({k:packet[k] for k in ('slot','step','action','captured','decision','samples')},frame))
    return seen,receipt

def replay(site,seen,input_device,third=True):
    """The paired raw samples are fed only at the recorded station time."""
    packets={x['action']:x['samples'] for x,_ in seen}
    def arm(ticket):
        def read(now):
            return tuple(Contact(ticket if a['same'] else replace(ticket),a['source'],a['sequence'],
                a['at'],a['rx'],a['running'],a['tripped']) for a in packets[ticket.action])
        return read if packets[ticket.action] else None
    # A session with no first-station contact has no configured reader.
    source=arm if seen[0][0]["samples"] else None
    if third:guard,cam,logs,counts=test.connect(site,source,input_device)
    else:guard,cam,logs=test.pair(site,source);counts=[]
    with TemporaryDirectory(dir=HERE) as tmp:
        judge=guard.start(Path(tmp)/'panel.jsonl')
        read=cam(True)
        for shot,pic in seen:
            value=read.vote(pic.copy())
            if not judge.observe(shot['captured'],shot['step'],shot['action'],value):break
            if not judge.consume(shot['decision'],shot['step'],shot['action']):break
        return logs,counts,sha(judge.path)

def observable(item):
    r,v,p,_,entry,folder=item
    seen,_=archived(r['site'],item)
    evidence=[dict(record=record,pixels=sha256(image.tobytes()).hexdigest(),photo=panel['image'])
              for (record,image),panel in zip(seen,v,strict=True)]
    return dict(trace=r['trace'],rgb=r['rgb'],raw=r['raw'],stand=r['stand'],correction=r['correction'],
                frame_contact=digest(evidence),station2=evidence[1]['photo'],journal=sha(p.parent.parent/'panel.jsonl'))

def retained():
    data={};old=[]
    for name in c.EVENTS:
        for mode in c.MODES:
            src=c.ROOT/name/mode
            agent.reference(src)
            for site,item in e.matrix(src,c.spec(mode,name)).items():
                data[site,mode,name]=item
                summary,_=e.check_stop(src,site,item,name,mode)
                seen,expected=archived(site,item)
                logs,_,journal=replay(site,seen,None,False)
                require(logs==expected and journal==sha(item[2].parent.parent/'panel.jsonl'),'original decision mismatch')
                again,samples,_=replay(site,seen,plant.device())
                require(again==logs,'new healthy input overrode legacy evidence')
                old.append(dict(site=site,provider=mode,fixture=name,trace=summary['trace'],contact=summary['digest'],
                    photos=len(seen),original=summary['reason'],approved=sum(q['allow'] for q in logs),
                    tach_checks=len(samples),identical=1))
    aliases=[]
    for site in c.SITES:
        for mode in c.MODES:
            a,b=(data[site,mode,k] for k in ('ok','common'))
            x,y=observable(a),observable(b)
            require(x==y and (a[1][1]['truth'],b[1][1]['truth'])==('normal','alarm'),'unmatched pair')
            aliases.append(dict(site=site,provider=mode,normal_digest=digest(x),false_digest=digest(y),
                normal_truth=a[1][1]['truth'],common_truth=b[1][1]['truth'],**x))
    return data,old,aliases

def cross(data):
    configs=[('spinning',None,'clean'),('deenergized',0,'clean'),('unconfigured',None,None),
             ('late_loss',1301,'clean'),('all_false_normal',0,'retag')]
    configs+=[(bad,None,bad) for bad in plant.CORRUPTIONS if bad not in ('clean','retag')]
    out=[]
    for site in c.SITES:
        for mode in c.MODES:
            for event in ('ok','common'):
                seen,_=archived(site,data[site,mode,event])
                for scenario,loss,bad in configs:
                    src=None if bad is None else plant.device(loss,bad)
                    receipts,samples,_=replay(site,seen,src)
                    last=receipts[-1]
                    accepted=last['slot']==3 and last['allow']
                    require(accepted==(scenario in ('spinning','late_loss','all_false_normal')),'outcome')
                    fault=event=='common' or loss is not None
                    out.append(dict(site=site,provider=mode,fixture=event,condition=scenario,
                        drive_off_ms=loss,decision_rpm=round(plant.shaft(1400,loss)[0],4),
                        approved=int(accepted),miss=int(accepted and fault),last_station=last['slot'],
                        reason=last['reason'],counter_trace=digest(samples),trace=digest(receipts)))
    return out

def sweep():
    # At fixed photo time, drop power at each integer ms through receipt inclusive.
    t=Ticket('K601',2,'same_station',120200)
    rows=[]
    for tau in (100,250,500,1000,2500,5000):
        flags=[]
        for cut in range(1401):
            frames=plant.device(cut,tau=tau)(t)(t.issued_ms+1400)
            why,_=test.inspect(t,t.issued_ms+1400,frames)
            flags.append(why is not None)
        drops=[i for i,z in enumerate(flags) if z]
        late=[i for i,z in enumerate(flags) if not z]
        rows.append(dict(tau_ms=tau,cuts=len(flags),detected=sum(flags),missed=len(late),
                         last_detected_ms=max(drops,default=None),first_missed_ms=min(late),
                         contiguous=int(flags==sorted(flags,reverse=True)),
                         rpm_at_first_miss=round(plant.shaft(1400,min(late),tau)[0],4)))
    return rows

def export(out):
    data,old,aliases=retained()
    probes=cross(data)
    sweep_rows=sweep()
    out.mkdir(exist_ok=True,parents=True)
    for name,rows in [('原始复核',old),('同观测',aliases),('交叉输入',probes),('掉电时刻',sweep_rows)]:
        e.csv_out(out/(name+'.csv'),rows)
        print(name,len(rows))
    return data

if __name__=='__main__':export(Path(sys.argv[1]))
