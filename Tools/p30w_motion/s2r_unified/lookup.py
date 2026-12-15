"""Offline queries of the recovered inventory. No control or network adapter."""
from contextlib import closing
from functools import lru_cache
from pathlib import Path
import hashlib,json,sqlite3,sys
HOME=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_unified/main'

@lru_cache(maxsize=2)
def identity(src,version):
    with src.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def lookup(kind,*args):
    file=HOME/'巡检.sqlite3'
    stat=file.stat()
    observed=identity(file,(stat.st_ino,stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns))
    if observed!=json.loads((HOME/'回读.json').read_text())['sqlite_sha256']:
        raise ValueError('changed database')
    with closing(sqlite3.connect(file.as_uri()+'?mode=ro&immutable=1',uri=True)) as db:
        db.row_factory=sqlite3.Row
        db.execute('PRAGMA query_only=ON')
        def rows(sql,*values):
            return [dict(r) for r in db.execute(sql,values)]
        if kind=='site' and len(args)==1:
            site=args[0]
            ref=rows('SELECT DISTINCT site,family,label,prior_both FROM unified_patrol WHERE site=?',site)
            if len(ref)!=1:raise ValueError('unknown layout')
            info=ref[0]
            cols='profile,complete,qualified,reason,fault_ms,alert_ms,identified,visits,trace,full_path'
            runs=rows('SELECT '+cols+' FROM unified_patrol WHERE site=? UNION ALL SELECT '+cols+
                      ' FROM unified_restore WHERE site=? ORDER BY profile',site,site)
            if len(runs)!=16:raise ValueError('incomplete layout')
            return dict(live=False,**info,runs=runs)
        if kind=='motion' and len(args)==1:
            parts=rows('SELECT * FROM unified_align WHERE key=? ORDER BY first_ns,last_ns',args[0])
            if not parts:raise ValueError('unknown action')
            links=rows('SELECT * FROM unified_clock_links WHERE key=? ORDER BY board,kind',args[0])
            return dict(live=False,segments=parts,intervals=links)
        if kind=='window' and len(args)==3:
            session=args[0]
            first,last=map(int,args[1:])
            spans=rows('SELECT lane,first_ns,last_ns FROM unified_epochs WHERE span=?',session)
            if not (len(spans)==3 and all(r['first_ns']<=first<last<=r['last_ns'] for r in spans)):
                raise ValueError('outside the three-stream overlap')
            data=dict(live=False,span=session,first_ns=first,last_ns=last)
            for key,table in (('board','unified_events'),('rx','unified_stalls')):
                data[key]=rows('SELECT * FROM '+table+' WHERE span=? AND previous_board<? AND board>? ORDER BY board,channel',
                               session,last,first)
            return data
        raise ValueError('site V706 | motion D1 | window SPAN FIRST_BOARD_NS LAST_BOARD_NS')

if __name__=='__main__':
    try:print(json.dumps(lookup(*sys.argv[1:]),ensure_ascii=False,indent=2))
    except (ValueError,TypeError) as exc:raise SystemExit(str(exc))
