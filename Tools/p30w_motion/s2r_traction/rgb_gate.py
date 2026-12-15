"""Offline single-use delivery. A positive can only inhibit motion."""
from s2r_rgb.feed import Buffer,MS
from s2r_rgb.inputs import require

STEP=20*MS
TTL=250*MS
METHODS=('legacy','strict','early')


def legacy(r):
    return dict(r,seq=dict.fromkeys(('video0','video2'),r['seq']),boot=0,window=0,
                sync_ns=r.get('skew_ns',0),pair=True,ref=True,gap_ms=r.get('gap_ns',0)/MS,
                near=int(r['people_risk']),uncertain=0,obstacle=r['alarm'],retained=False)


def telemetry_events(data,limits,start,end):
    """Host silence trips on a local timeout even if a delayed packet arrives before polling.
    A board gap cannot be known until receipt. Never infer dead time from the next frame.
    """
    out=[]
    for kind,limit in limits.items():
        stamps,hosts,chunks,lines=data[0,kind]
        require(hosts[0]<=start<end<=hosts[-1],'telemetry coverage')
        for i in range(1,len(hosts)):
            if hosts[i]<start or hosts[i-1]>end:continue
            for clock,gap,cap,at in [
                ('rx',hosts[i]-hosts[i-1],STEP,hosts[i-1]+STEP+1),
                ('board',stamps[i]-stamps[i-1],limit,hosts[i])]:
                if gap>cap and start<=at<=end:
                    out.append(dict(at_ns=at,kind=kind+'_'+clock,gap_ns=gap,cap_ns=cap,
                      prev_host_ns=hosts[i-1],host_ns=hosts[i],chunk=chunks[i],line=lines[i]))
    return sorted(out,key=lambda x:x['at_ns'])


class Gate:
    """Rows are a scheduled replay. tick() never takes a value before its delivery.
    handoff: from this point an independent virtual stream may cover the initial wait
    until the first complete delivery, a veto or the end of the 250 ms budget.
    """
    def __init__(self,rows,method,faults=(),handoff=None):
        require(method in METHODS and len(rows)>0,'configuration')
        require(all(a['ready_ns']<b['ready_ns'] for a,b in zip(rows,rows[1:])),'clock')
        self.rows=rows
        self.method=method
        self.alarms=sorted((ts,r['batch'],who,cam) for r in rows for ts,who,cam in r['early'])
        self.faults=sorted(faults)
        self.old=Buffer(list(map(legacy,rows))) if method=='legacy' else None
        self.j=self.i=self.k=0
        self.base=None
        self.handoff=handoff
        self.last=None
        self.fail=False
        self.stop=False

    def tick(self,now,proof=True):
        require(type(now) is int and (self.last is None or now>self.last),'tick order')
        gap=self.last is not None and now-self.last>STEP
        self.last=now
        alarm=[];fault=[];full=[]
        while self.k<len(self.faults) and self.faults[self.k][0]<=now:
            fault.append(self.faults[self.k][1])
            self.k+=1
        while self.j<len(self.alarms) and self.alarms[self.j][0]<=now:
            alarm.append(self.alarms[self.j])
            self.j+=1
        while self.i<len(self.rows) and self.rows[self.i]['ready_ns']<=now:
            full.append(self.rows[self.i])
            self.i+=1
        r=self.rows[self.i-1] if self.i else None
        age=now-r['ready_ns']+r['age_ns']+r['conversion_ns'] if r else None
        issues=[]
        handover=(r is None and self.handoff is not None and 0<=now-self.handoff<=TTL-STEP)
        person=any(v['people_risk'] for v in full)
        block=any(v['alarm'] for v in full)
        if self.method=='legacy':
            if r is None:
                if not handover:issues.append('unavailable')
            else:
                if self.base is None:
                    self.base=now
                    self.old.base=now
                require((now-self.base)%MS==0,'legacy timebase')
                event=self.old.consume((now-self.base)//MS)
                require(event['received']==[u['batch'] for u in full],'receipt mismatch')
                if event['invalid']:issues.append('legacy_invalid')
                block=event['reason'] not in ('invalid','no_alarm')
                person=event['reason'] in ('near','uncertain')
        else:
            issues+=fault
            if gap:issues.append('tick_gap')
            if self.method=='early' and alarm:
                person|=any(a[2] for a in alarm)
                block=True
            for j,v in enumerate(full,self.i-len(full)):
                issues+=v['invalid']
                if not v['strict_links']:issues.append('triple')
                if j and v['seq']!=self.rows[j-1]['seq']+1:issues.append('sequence')
                if j and v['ready_ns']-self.rows[j-1]['ready_ns']>TTL:issues.append('output_gap')
                if now-v['ready_ns']+v['age_ns']+v['conversion_ns']>TTL:issues.append('expired')
            if not full and not handover:issues.append('no_new_full')
            if age is not None and not 0<=age<=TTL-STEP:issues.append('budget')
        self.fail|=bool(issues)
        self.stop|=bool(self.fail or block or person or not proof)
        admit=not self.stop
        return dict(admit=admit,invalid=self.fail,person=bool(person),block=bool(block),
            issues=issues,full=[u['batch'] for u in full],alerts=[a[1] for a in alarm],
            first_people=any(a[2] for a in alarm),telemetry=fault,age_ns=age,
            batch=r['batch'] if r else None,source='virtual' if handover else 'replay',
            proof=bool(proof))
