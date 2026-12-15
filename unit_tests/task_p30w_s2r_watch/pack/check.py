"""Verify the N415 frozen file inventory and observed local runtime without executing a scene."""
from pathlib import Path
import hashlib,sys,csv,tarfile,json,importlib.util
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('replay',HERE.parents[2]/'Tools/p30w_motion/s2r_watch/pack_replay.py')
p=importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
doc=HERE/'正式'
kit=HERE/'local'
def rows(name):
    with (doc/name).open(encoding='utf-8-sig') as fh:return list(csv.DictReader(fh))
records=p.load_inputs(kit)
p.check(records==rows('直接依赖.csv'),'different frozen inputs')
p.check(p.digest(kit/'local.tar')==p.KIT,'different supplement')
expected={r['path']:r for r in records if r['archive']=='0'}
p.check(len(expected)==305,'supplement count')
with tarfile.open(kit/'local.tar','r:') as archive:
    for item in archive:
        p.check(item.isfile() and item.name in expected,'unexpected entry')
        with archive.extractfile(item) as stream:
            p.check(hashlib.file_digest(stream,'sha256').hexdigest()==expected.pop(item.name)['sha256'],'changed item')
p.check(not expected,'omissions')
roots={'python':p.RUNTIME,'isaac':p.ISAAC,'agent':p.AGENT,'system':Path('/usr/lib'),'system64':Path('/usr/lib64')}
deps=rows('运行文件.csv')
for row in deps:
    source=roots[row['mount']]/p.safe(row['path'])
    with source.open('rb') as f:
        p.check(hashlib.file_digest(f,'sha256').hexdigest()==row['sha256'],'runtime changed '+row['path'])
results=json.loads((doc/'隔离验证.json').read_text())
p.check([i['test'] for i in results]==['archive','urdf','policy','agent','onnx','ready'],'wrong trials')
p.check([i['exit_code'] for i in results]==[1,1,1,1,1,0],'negative controls')
p.check(results[-1]['digests']['trace']==p.TRACE and results[-1]['receipt_sha256']==p.ACCEPT,'trace')
print('MATCH','project',len(records),'runtime',len(deps),'trials',len(results))
