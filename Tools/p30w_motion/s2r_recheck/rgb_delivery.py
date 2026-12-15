"""Profile one frozen inference with an early warning tap. All input is local archival data."""
import os
import sys
from pathlib import Path
import time
import json
from s2r_rgb import fresh
from s2r_rgb.inputs import require, sha, jsonl, lines, write, PRED, V10
from s2r_rgb.budget import fetch

FIELDS=('camera','sequence','segment','idx','sha256')


def identity(a,b):
    return all(a.get(k) is not None and a[k]==b.get(k) for k in FIELDS)


def timing(rx,decode,cpu,gpu,early,final):
    require(len(rx)==len(decode) and len(rx) in (1,2) and
            all(type(n) is int and n>0 for n in rx+decode) and 0<early<=final,'invalid service')
    starts=[None]*len(rx)
    for j in sorted(range(len(rx)),key=rx.__getitem__):
        cpu=max(rx[j],cpu)
        starts[j]=cpu
        cpu+=decode[j]
    inference=max(cpu,gpu)
    return starts,inference,inference+early,inference+final


def profile(root,dest):
    def offline(event,args):
        if event in ('socket.connect','socket.getaddrinfo','socket.sendto'):
            raise RuntimeError('offline only')
    sys.addaudithook(offline)
    os.environ['HF_HUB_OFFLINE']=os.environ['TRANSFORMERS_OFFLINE']='1'
    pairs,_=fresh.verified()
    sys.path.insert(0,str(V10))
    from policy10 import Patrol10
    from overlap9 import overlap, build, torch, cv2
    from source import read
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    net=overlap(build(),[fresh.decode(p) for p in pairs[:2]])
    torch.cuda.synchronize()
    now=time.perf_counter_ns
    print('frozen V10',torch.cuda.get_device_name(),flush=True)
    dest.mkdir(parents=True,exist_ok=False)
    source_old=V10/'predictions.jsonl.gz'
    source_new=root/'本场检测/frames.jsonl'
    require(sha(source_old)==PRED and sha(source_new)=='69cad9401d16a60cd39b2cd1481c7cf0725e80053ed068aab2d6dd6f7dfb0eca','references')
    meta=dict(gpu=torch.cuda.get_device_name(),opencv=cv2.__version__,torch=torch.__version__,
              code=sha(Path(__file__)),v10=fresh.LOCK,source_old=PRED,source_new=sha(source_new),streams={})
    for group,source in [('current',source_new),('old',source_old)]:
        rows,by_id,_=fetch(root,group)
        truth=iter(jsonl(source))
        net.fresh()
        policy=Patrol10()
        observe=net.lane.one
        def tap(*args,**kw):
            result=observe(*args,**kw)
            base=fresh.anonymous(result['tuned'])
            intermediate.append((base,now()))
            return result
        net.lane.one=tap
        results=[]
        mismatch=0
        for k,b in enumerate(rows):
            expected=by_id[k]
            views=[b['views'][x['camera']] for x in expected]
            rx=[x['host_ns'] for x in views]
            frames=[None]*len(rx)
            durations=[None]*len(rx)
            for j in sorted(range(len(rx)),key=rx.__getitem__):
                f=views[j]
                begin=now()
                if group=='current':
                    frames[j]=fresh.decode([pairs[k][j]])[0]
                else:
                    frames[j]=read(f['camera'],f['segment'],f['idx'])
                require(identity(f,frames[j][1]),'JPEG SHA or ID')
                durations[j]=now()-begin
            intermediate=[]
            start=now()
            features=net.eval(frames)
            pred=[policy.process(im,*x) for (im,_),x in zip(frames,features,strict=True)]
            torch.cuda.synchronize()
            final=now()-start
            elapsed=intermediate[-1][1]-start
            reports=[]
            for f,ref,head,obs,(ego,full) in zip(views,expected,intermediate,features,pred,strict=True):
                stored=next(truth)
                require(identity(f,stored),'mixed frames')
                actual=fresh.anonymous(full)
                expected_full=fresh.anonymous(stored['V10']) if group=='old' else {q:stored[q] for q in actual}
                ok=(head[0]=={q:ref[q] for q in head[0]} and actual==expected_full and
                    bool(obs[0]['fallback'])==ref['fallback'] and (actual['alarm'] or not head[0]['alarm']))
                if group=='old':
                    ok=ok and json.loads(json.dumps([ego,full]))==[stored['ego'],stored['V10']]
                else:
                    ok=ok and bool(ego['valid'])==stored['ego_valid']
                mismatch+=not ok
                reports.append(dict(**{q:f[q] for q in FIELDS},first=head[0],full=actual,
                    first_cost_ns=head[1]-start,exact=ok))
            results.append(dict(batch=k,rx=rx,decode_ns=durations,early_ns=elapsed,full_ns=final,views=reports))
            if k%200==0:print(group,k,'first/full ms',elapsed/1e6,final/1e6,'diff',mismatch,flush=True)
        require(next(truth,None) is None,'count')
        path=dest/(group+'.jsonl')
        lines(path,results)
        meta['streams'][group]=dict(n=len(results),different=mismatch,sha256=sha(path))
        print(group,meta['streams'][group],flush=True)
    write(dest/'profile.json',meta)


if __name__=='__main__':
    profile(*map(Path,sys.argv[1:]))
