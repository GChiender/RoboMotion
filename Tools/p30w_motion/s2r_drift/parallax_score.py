"""Score held-out image residuals with frozen, camera-specific reference thresholds."""
from .parallax_run import *
from .parallax_math import decide
from s2r_async.clock_tools import lines
import sys,platform,datetime
from collections import defaultdict

def number(v):return float(v) if v is not None and v!='' else None

def metrics(xs):
    a=[number(x) for x in xs if number(x) is not None]
    return dict(n=len(xs),supported=len(a),p50=float(np.median(a)) if a else None,
                p95=float(np.percentile(a,95)) if a else None,peak=max(a) if a else None)
def decorate(out,g):
    rows=read(out/(g+'窗口.csv'))
    z=lines(signed(out.parent/'本台图像时序01','full.jsonl'))
    clocks=read(signed(out.parent/'图像交付核对01','逐对预算.csv'))
    for t in rows:
        i=int(t['seq']);j=int(t['k']);c=CAMS.index(t['camera'])
        lo=min(i,int(t['j']))
        u=[k['views'][c] for k in z[lo:j+1]]
        t.update(marked=sum(int(x['near'] or x['uncertain'])>0 for x in u),
                n_images=len(u),flags=sum(bool(x['bad'] or x['prior_strict']=='0')for x in clocks[lo:j+1]),
                endpoint_alert=int(any(u[r]['near'] or u[r]['uncertain'] for r in (0,-1))))
    return rows

def calibrate(rows):
    limits={}
    for c in CAMS:
        quiet=[r for r in rows if r['camera']==c and r['variant']=='quiet' and float(r['peak_rad_s'])<=.02]
        motion=[r for r in rows if r['camera']==c and r['variant']=='local' and r['turns']=='1']
        stat=lambda group:metrics([x['h50'] for x in group])
        q,m,u=stat(quiet),stat(motion),stat([r for r in quiet if r['marked']==0])
        base=max(q['p95'],m['p95'])
        alternative=max(m['p95'],u['p95']) if u['supported']>=3 else m['p95']
        limits[c]=dict(all=base,aux=alternative,quiet=q,local=m,unmarked=u)
    return limits

def vote(rows,limits,keys):
    cases=defaultdict(dict)
    for r in rows:
        k=tuple(r[z]for z in keys);cases[k][r['camera']]=r
    out=[]
    for key,both in cases.items():
        need(set(both)==set(CAMS),'mirror missing')
        rec=dict(zip(keys,key))
        h=[number(both[c]['h50'])for c in CAMS]
        for c,v in zip(CAMS,h):
            rec[c+'_h50']=v
            rec[c+'_n']=int(both[c]['n'])
            rec[c+'_cells']=int(both[c]['cells'])
            if 'marked' in both[c]:
                t=both[c]
                rec[c+'_marked']=t['marked'];rec[c+'_images']=t['n_images'];rec[c+'_flags']=t['flags']
                rec[c+'_wpeak']=float(t['peak_rad_s']);rec[c+'_yaw']=float(t['yaw_deg'])
        for label in ['all','aux']:
            rec[label]=decide(h,[limits[c][label] for c in CAMS])
        out.append(rec)
    return out

def count(u):
    return dict(n=len(u),missing=sum(r['all']==-1 for r in u),original=sum(r['all']==1 for r in u),
                secondary=sum(r['aux']==1 for r in u))
def report(out,g,rows,limits):
    votes=vote(rows,limits,('variant','event','turns','seq'))
    write(out/(g+'双侧.csv'),votes)
    probes=vote(read(out/(g+'像素探针.csv')),limits,('mask','px','seq'))
    pulse=[]
    for pattern in ('plane','moving','layers','radial'):
        for value in SIZES:
            subset=[t for t in probes if t['mask']==pattern and float(t['px'])==value]
            pulse.append(dict(mask=pattern,px=value,**count(subset)))
    write(out/(g+'探针汇总.csv'),pulse)
    kval=[];groups=[]
    for v,turns in [('quiet',0),('local',1),('loop',1),('nearest',1),('one_step',1),('loop',2)]:
        for name in ('all','left','right') if turns else ('all',):
            def match(r):
                return (r['variant']==v and int(r['turns'])==turns and
                   (name=='all' or int(r['event'])%2==int(name=='left')))
            sub=[r for r in votes if match(r)]
            if not sub:continue
            tag=dict(variant=v,turns=turns,part=name)
            groups.append(dict(**tag,**count(sub)))
            for c in CAMS:
                f=[r for r in rows if match(r) and r['camera']==c]
                for metric in ['h50','angular_proxy','h75','raw','translation','fb_median','n']:
                    result=metrics([r[metric] for r in f])
                    kval.append(dict(**tag,camera=c,metric=metric,**result))
    write(out/(g+'判定.csv'),groups);write(out/(g+'分位.csv'),kval)
    print('pair results',groups,flush=True)
    print('feature thresholds',limits)
    print('pulses',pulse)

def checkfiles(out,dt):
    root=out.parent
    return dict(plan={q.name:digest(q) for q in [dt/'plan.md',dt/'secondary.md']},
                code={p.name:digest(p)for p in sorted(Path(__file__).parent.glob('parallax*.py'))},
                input={k:digest(root/k/'SHA256SUMS')for k in ['图像交付核对01','转向回环01','本台图像时序01']},
                tables={p.name:digest(p)for p in sorted(out.glob('D1*.csv'))},
                util=digest(Path(__file__).parent.parent/'s2r_async/clock_tools.py'))

def main(s,out,dt,g):
    if g=='D1':
        if not (out/'D1窗口.csv').exists():Trial(s,out,g).run()
        rows=decorate(out,g)
        limits=calibrate(rows)
        report(out,g,rows,limits)
        lock=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),limit=limits,files=checkfiles(out,dt),
                  python=platform.python_version(),opencv=cv2.__version__,np=np.__version__)
        dump(out/'冻结.json',lock)
    else:
        need(g=='D2','unknown group')
        lock=json.loads((out/'冻结.json').read_text())
        need(lock['files']==checkfiles(out,dt),'lock mismatch')
        Trial(s,out,g).run()
        rows=decorate(out,g)
        report(out,g,rows,lock['limit'])
        sets=[read(out/(k+'帧.csv'))for k in ('D1','D2')]
        h=[{r['sha256'] for r in group}for group in sets]
        need(not h[0]&h[1],'image overlap')
        print('distinct',list(map(len,h)))
if __name__=='__main__':main(*map(Path,sys.argv[1:4]),sys.argv[4])
