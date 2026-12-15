"""Exercise one temporary loopback simulator and compare it with frozen P75 work orders."""
from pathlib import Path
from urllib.request import Request,build_opener,HTTPRedirectHandler,ProxyHandler
from urllib.error import HTTPError
from collections import Counter
from time import monotonic,sleep
import csv,hashlib,json,math,sys

HERE=Path(__file__).resolve().parent
TASKS=HERE.parents[1]/'task_p30w_s2r_legspeed/sight/实跑/工单.csv'
PIN='f05aca2ce4b5696e48637a4ee4706705c4de0b8561456c848cc9cc24a29a006f'
HOST='http://127.0.0.1:18765'
HEAD={'Origin':HOST,'Content-Type':'application/json','X-P30W':'sim'}
class Direct(HTTPRedirectHandler):
    def redirect_request(self,*args):
        raise AssertionError('Only the temporary loopback service is allowed')
client=build_opener(ProxyHandler({}),Direct())
def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()

class Run:
    def __init__(self):
        self.t=monotonic()
        self.report=dict(script=sha(Path(__file__)),reference=sha(TASKS),host=HOST,
                         checks=[],http=Counter(),comparisons={},failed=[])
        self.generation=None
        self.last=None
        self.phase='start'
        assert self.report['reference']==PIN
        with TASKS.open(encoding='utf-8-sig') as f:
            self.expected={r['case']:r for r in csv.DictReader(f) if r['site']=='P75'}
    def record(self,key,**args):
        row=dict(phase=self.phase,check=key,wall_s=round(monotonic()-self.t,4),**args)
        self.report['checks'].append(row)
        print(json.dumps(row,ensure_ascii=False),flush=True)
    def request(self,op=None,*,headers=None,code=None,**params):
        if op:
            p=dict(op=op,generation=self.generation)
            p.update(params)
            req=Request(HOST+'/command',json.dumps(p,allow_nan=False).encode(),HEAD if headers is None else headers)
        else:req=Request(HOST+'/state')
        try:
            with client.open(req,timeout=8) as f:
                status=f.status
                body=f.read()
        except HTTPError as e:
            status=e.code;body=e.read()
        self.report['http'][f'{op or "GET"} {status}']+=1
        if code:
            assert status in code,(op,'expected refusal',status,body[:140])
            return status
        assert status in (200,201,202,204),(op,status,body[:240])
        if not op:return json.loads(body)
    def state(self,loose=False):
        s=self.request()
        self.last=s
        assert type(s['generation']) is int and (loose or s['generation']==self.generation),('generation',self.generation,s.get('generation'))
        assert s['status'] in ('paused','loading','running','finished'),('state',s.get('status'),s.get('error'))
        f=s['frame']
        if f:
            assert type(f['ms']) in (int,float) and f['ms']>=0
            for k in ('cmd','q','v','xyz'):
                assert isinstance(f[k],list) and len(f[k]) and all(type(v) in (int,float) and math.isfinite(v) for v in f[k]),('frame',k)
            assert len(f['cmd'])==len(f['xyz'])==3 and len(f['q'])==len(f['v'])==16
        return s
    def wait(self,check,limit=15,loose=False,keep=False):
        start=monotonic();nextbeat=start+.95
        while monotonic()-start<limit:
            s=self.state(loose)
            if check(s):return s
            if keep and monotonic()>=nextbeat:
                self.request('heartbeat')
                nextbeat=monotonic()+.95
            sleep(.035 if not keep else .09)
        raise TimeoutError((self.phase,self.last['status'],(self.last['frame'] or {}).get('ms')))
    def reset(self,case,mode):
        old=self.state(True)['generation']
        self.generation=old
        self.request('reset',site='P75',case=case,mode=mode)
        s=self.wait(lambda x:x['generation']!=old and x['status']=='paused',35,True)
        self.generation=s['generation']
        assert self.generation>old and s['result'] is None
        assert (s['site'],s['case'],s['mode'])==('P75',case,mode)
        f=s['frame']
        assert not f or f['ms']==0,('reset frame',f and f['ms'])
        self.record('reset',case=case,mode=mode,old=old,new=self.generation,frame_ms=f and f['ms'])
        return old
    def stopped(self,s,seconds=.22):
        sleep(seconds)
        new=self.state()
        assert new['status']==s['status'] and new['frame']==s['frame'],('unstable',s['status'],new['status'])
    def auto(self,case):
        self.reset(case,'auto')
        self.request('step')
        step=self.wait(lambda s:s['status']=='paused' and s['frame'] and s['frame']['ms']>0,5)
        f=step['frame']
        assert f['ms']==20,('step',f['ms'])
        self.stopped(step)
        self.record('single_step',ms=f['ms'],q_len=len(f['q']),v_len=len(f['v']))
        self.request('rate',value=16)
        start=monotonic()
        self.request('play')
        self.wait(lambda s:s['status']=='running' and s['frame']['ms']>=1020,10,keep=True)
        self.request('pause')
        s=self.wait(lambda x:x['status']=='paused')
        ms=s['frame']['ms']
        assert ms>20 and ms%20==0 and s['rate']==16
        self.record('rate_pause',rate=16,ms=ms,elapsed_s=round(monotonic()-start,4),echo=s.get('rate'))
        self.stopped(s,.35)
        self.request('play')
        self.wait(lambda x:x['status']=='running' and x['frame']['ms']>ms,10,keep=True)
        done=self.wait(lambda x:x['status']=='finished' and x['result'] is not None,160,keep=True)
        result=done['result']
        expected=self.expected[case]
        keys=['trace','log','outcome','reason']
        keys+=[k for k in ('stop_ms','frames','ms','scan_sha','rgb','receipt','tape') if k in result]
        compared={k:dict(expected=expected[k],actual=result.get(k),match=str(result.get(k))==expected[k]) for k in keys}
        self.report['comparisons'][case]=compared
        bad=[k for k,x in compared.items() if not x['match']]
        self.record('freeze_match',case=case,ms=done['frame']['ms'],keys=keys,bad=bad)
        assert not bad,('divergence',bad)
        assert done['frame']['ms']==int(expected['ms']),('duration',done['frame']['ms'],expected['ms'])
        self.stopped(done)
    def manual(self):
        old=self.reset('clear','manual')
        self.reject('obsolete','play',(409,),generation=old)
        self.request('rate',value=1)
        seen=[]
        for _ in range(5):
            self.request('drive',key='w',value=.25)
            sleep(.15)
            s=self.state()
            assert s['status']=='running' and s['frame']
            seen.append(s['frame']['cmd'])
        self.record('renewed_drive',samples=seen)
        assert all(0<x[0]<=.25 and x[1:]==[0,0] for x in seen)
        assert seen[-1]==[.25,0,0] and [x[0] for x in seen]==sorted(x[0] for x in seen)
        zero=self.wait(lambda s:s['status']=='running' and not any(s['frame']['cmd']),1.2)
        self.record('drive_timeout',ms=zero['frame']['ms'])
        self.request('drive',key='w',value=.25)
        sleep(.15)
        self.request('drive',key='w',value=.25)
        self.wait(lambda s:s['frame']['cmd']==[.25,0,0],1)
        self.request('zero')
        zero=self.wait(lambda s:not any(s['frame']['cmd']),.8)
        self.record('zero',ms=zero['frame']['ms'])
        self.request('heartbeat')
        start=monotonic()
        idle=self.wait(lambda s:s['status']=='paused',4)
        elapsed=monotonic()-start
        assert elapsed>=1.5 and not any(idle['frame']['cmd'])
        self.record('read_only_lost_heartbeat',elapsed_s=round(elapsed,4),ms=idle['frame']['ms'])
        self.stopped(idle,.25)
        self.request('drive',key='w',value=.25)
        sleep(.15)
        self.request('drive',key='w',value=.25)
        self.wait(lambda s:s['frame']['cmd']==[.25,0,0],1)
        old=self.reset('low','auto')
        self.reject('stale_after_switch','drive',(409,),generation=old,key='w',value=.25)
        self.stopped(self.state())
    def reject(self,name,op,expected=(400,403,409,415,422),**args):
        status=self.request(op,code=expected,**args)
        self.record(name,op=op,status=status)
    def invalid(self):
        self.reset('clear','manual')
        s=self.state()
        for k,op,kw in [('unknown_op','invalid',{}),('bad_rate','rate',dict(value=999)),('bad_direction','drive',dict(key='bad',value=.25)),
                       ('bad_speed','drive',dict(key='w',value=100)),('bad_case','reset',dict(site='P75',case='invalid',mode='auto')),
                       ('bad_origin','play',dict(headers={**HEAD,'Origin':'http://127.0.0.1:18766'})),
                       ('missing_flag','play',dict(headers={k:v for k,v in HEAD.items() if k!='X-P30W'}))]:
            self.reject(k,op,(403,) if k in ('bad_origin','missing_flag') else (400,),**kw)
        self.stopped(s)
    def run(self,tests):
        for case in tests:
            self.phase=case
            try:
                if case in ('clear','common_low'):self.auto(case)
                elif case=='manual':self.manual()
                elif case=='invalid':self.invalid()
                else:raise ValueError(case)
            except Exception as e:
                f=dict(test=case,kind=type(e).__name__,msg=str(e)[:350])
                self.report['failed'].append(f)
                self.record('FAILED',**f)
                if self.generation is not None and self.last and self.last['generation']==self.generation:
                    try:self.request('pause')
                    except Exception:pass
            else:self.record('passed')
        self.report['ok']=not self.report['failed']
        return self.report['ok']
if __name__=='__main__':
    assert __debug__
    path=HERE/(sys.argv[1]+'.json')
    assert path.parent==HERE and not path.exists()
    instance=Run()
    ok=instance.run(sys.argv[2:] or ('clear','common_low','manual','invalid'))
    with path.open('x') as f:json.dump(instance.report,f,ensure_ascii=False,indent=2,allow_nan=False)
    sys.exit(int(not ok))
