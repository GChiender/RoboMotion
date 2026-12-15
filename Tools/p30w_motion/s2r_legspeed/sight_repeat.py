"""Optional independent physical reproduction of a previously integrated subset."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from .sight_patrol import run, parse, read, require, sha, patrol
from .sight_report import run as audit

def same_files(a,b):
    def signatures(d):
        return {f.name:sha(f) for f in d.iterdir() if f.is_file()}
    expected=signatures(a)
    require(expected and expected==signatures(b),'changed artifacts '+a.name)
    return len(expected)

def repeat(root,workers,site,case):
    source=root/'实跑'
    with TemporaryDirectory(dir=root) as scratch:
        scratch=Path(scratch)
        run(scratch,workers,site,case)
        audit(scratch,workers)
        for table in ('工单.csv','制动.csv'):
            if not (source/table).exists():
                require(not (scratch/'实跑'/table).exists(),'missing baseline')
                continue
            expected=[r for r in read(source/table)
                      if site in ('all',r['site']) and case in ('all',r['case'])]
            actual=read(scratch/'实跑'/table) if (scratch/'实跑'/table).is_file() else []
            require(expected==actual,'changed result '+table)
        jobs=read(scratch/'实跑/工单.csv')
        count=sum(same_files(patrol.audit.folder_for(source,r),
                             patrol.audit.folder_for(scratch/'实跑',r)) for r in jobs)
    print('identical',site,case,len(jobs),count)

if __name__=='__main__':repeat(*parse(sys.argv[1:]))
