"""Re-run each requested room only after the previous result confirms permission to continue."""
from pathlib import Path
from s2r_interleave.planner import candidates
from s2r_headstart.mission import drive
from s2r_headstart import grade
from s2r_unified.dispatch import receipt
from .runclock_scene import TAG,require,sha
from .runclock import WARM_MS
from .endurance import parse
import os,sys,json,traceback,subprocess,shutil

SITES=('V702','V703')
def write(p,v):
    with p.open('x') as out:print(json.dumps(v,ensure_ascii=False,indent=2),file=out)

def execute(dest,src):
    require(dest.is_absolute() and not dest.exists(),'new directory only')
    digest=sha(src) if src else None
    parse(src)
    dest.mkdir()
    if src:
        copy=dest/'clock.csv'
        with src.open('rb') as reader,copy.open('xb') as out:shutil.copyfileobj(reader,out)
        require(sha(copy)==digest,'clock changed')
        src=copy
    allowed={s for s,*_ in candidates()}
    require(set(SITES)<=allowed,'unapproved map')
    cut=None
    def log(entry):
        with (dest/'events.jsonl').open('a') as f:
            print(json.dumps(entry),file=f,flush=True)
            os.fsync(f.fileno())
        print(entry,flush=True)
    def runner(s):
        nonlocal cut
        try:
            p=dest/s
            p.mkdir()
            folder=p/'日志'
            folder.mkdir()
            key=folder/(s+'_'+TAG+'.log')
            argv=[sys.executable,'-Bum','s2r_continuum.longqueue','child',str(p),s,'first' if cut is None else str(cut)]
            argv.append(str(src))
            with key.open('x') as fd:
                status=subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=fd,stderr=subprocess.STDOUT)
            with key.with_suffix('.log.rc').open('x') as f:print(status.returncode,file=f)
            status.check_returncode()
            r,c,v=verify_site(p,s,cut,src)
            write(p/'result.json',dict(row=r,cross=c,stations=v,cut_ms=cut))
            if src:require(sha(src)==digest,'clock changed')
            cut=(cut+WARM_MS if cut is not None else 0)+r['end_ms']
            return dict(receipt(s,TAG,r,v,allowed),timing='continuous',pending_capture=r['pending_capture'],
                    within_slots=[x['station'] for x in v if x['within']],photos=[x['photo'] for x in v],
                    return_mm=r['home_mm'],return_deg=r['home_deg'],absolute_end_ms=cut)
        except Exception:
            traceback.print_exc()
            raise
    orders=dict.fromkeys(SITES,'continuous')
    state=drive(orders,runner,log)
    write(dest/'receipt.json',dict(state,planned=list(SITES),source_sha256=digest,simulation=True,device=False,authorized=False,
                     model_calls='scripted',coordinator='LangGraph',transit=False,hardware=False))
    require(not state.get('error'),'execution failed or unavailable')

def check_state(state,rows):
    n=len(rows)
    if (not n or state.get('error') or tuple(r['site'] for r in rows)!=SITES[:n] or
        tuple(state['pending'])!=SITES[n:]):return False
    def done(r):return bool(r['qualified'] and r['complete'] and r['visits']==3 and r['fault_ms'] is None)
    if not all(done(r) for r in rows[:-1]):return False
    if done(rows[-1]):return n==2 and state['state']=='COMPLETED' and not state['unfinished']
    return state['state']=='REVIEW' and len(state['unfinished'])==3-rows[-1]['visits']

from unittest.mock import patch
from . import runclock_external,runclock_audit,runclock_scene
def verify_site(p,s,cut,src):
    # parse checks every timing field against both the capture generator and the raw GPU table.
    import numpy as np
    from .auditclock import independent
    from .core import HERE,read
    table=np.asarray(independent(read(HERE/'长测/整场.csv')[8:]))
    require(np.array_equal(table,np.asarray(parse(src))),'recomputed clock')
    old,_=grade.reconstruct('ahead')
    fields=[0,1,2,3,5]
    require(np.array_equal(table[:len(old),fields],old[:,fields]),'initial clock drift')
    with patch.object(runclock_external,'parse',parse),patch.object(runclock_audit,'parse',parse),patch.object(
            grade,'reconstruct',lambda _: (table,runclock_audit.first_expiry(table))):
        return runclock_audit.audit(p,s,cut,src)

def child(p,s,cut,src):
    require(s in SITES and not os.environ['CUDA_VISIBLE_DEVICES'],'unexpected simulation')
    with patch.object(runclock_external,'parse',parse),runclock_scene.stage(
            s,None if cut=='first' else int(cut),Path(p),False,Path(src)):
        runclock_scene.capture.execute(Path(p)/'试验',s,TAG)

if __name__=='__main__':
    if sys.argv[1]=='child':child(*sys.argv[2:])
    else:execute(*map(Path,sys.argv[1:]))
