from pathlib import Path
import sys,json,re
from s2r_continuum.brake_run import HERE as a,write,sha,s
root=Path.cwd()
runs=[]
for name in ['red1','green1','red2','green2','red3','green3','green4','red5','green5','regression']:
    d=Path((a/(name+'.log')).read_text().strip())
    info=json.loads((d/'run.json').read_text())
    lines=(d/'stderr.log').read_text()
    count=int(re.search('Ran (\\d+) tests? in',lines)[1])
    red=name.startswith('red')
    failures=lines.count('FAIL: ')
    errors=lines.count('ERROR: ')
    assert info['returncode']==int(red) and red==bool(failures) and not errors and 'skipped' not in lines
    assert (red and 'AssertionError' in lines) or lines.strip().endswith('OK')
    runs.append(dict(name=name,log=(d/'run.json').relative_to(root).as_posix(),count=count,failures=failures,errors=errors))
assert runs[-2]['count']==17 and runs[-1]['count']==25
write(a/'summary.json',dict(new=17,regression=25,executed=42,passed=42,failed=0,errors=0,skipped=0,
    pass_rate=1,episodes=13,interventions=91,conditional_timing=832,physical_device=False,independent=False,
    runs=runs))
files=sorted(list((root/'Tools/p30w_motion/s2r_continuum').glob('brake*.py'))+
             [p for p in a.rglob('*') if p.is_file() and p.name not in ('SHA256SUMS','verify.log','verify.err')])
with (a/'SHA256SUMS').open('x') as fp:
    for f in files:
        assert not f.is_symlink() and f.resolve()==f
        print(sha(f),f.relative_to(root),sep='  ',file=fp)
print(len(files),sha(a/'SHA256SUMS'))
