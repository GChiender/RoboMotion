"""Re-run each requested room only after the previous result confirms permission to continue."""
from pathlib import Path
from s2r_interleave.planner import candidates
from s2r_headstart.mission import drive
from s2r_headstart import grade
from s2r_unified.dispatch import receipt
from .runclock_scene import TAG,require,sha
from .runclock import WARM_MS
from .runclock_external import parse
import os,sys,json,traceback,subprocess,shutil

SITES=('V702','V703','V706')
def write(p,v):
    with p.open('x') as out:print(json.dumps(v,ensure_ascii=False,indent=2),file=out)

def execute(dest,src=None):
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
            argv=[sys.executable,'-Bum','s2r_continuum.runclock_scene',str(p),s,'first' if cut is None else str(cut)]
            if src:argv.append(str(src))
            with key.open('x') as fd:
                status=subprocess.run(argv,stdin=subprocess.DEVNULL,stdout=fd,stderr=subprocess.STDOUT)
            with key.with_suffix('.log.rc').open('x') as f:print(status.returncode,file=f)
            status.check_returncode()
            if cut is None and not src:
                r,c,v=grade.score((p,'ahead',s,TAG))
            else:
                from .runclock_audit import audit
                r,c,v=audit(p,s,cut,src)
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
if __name__=='__main__':execute(*map(Path,sys.argv[1:]))
