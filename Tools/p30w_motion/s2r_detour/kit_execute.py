"""Restore from offline files using system Python, zstd and bwrap only."""
from tempfile import TemporaryDirectory
from pathlib import Path
import sys,os,csv,json
from kit_build import check,sha,emit,install,execute,command
from kit_seed import seed,verify
from kit_trial import trial,ACCEPT,TRACE

def missing(blank,temp,module):
    cmd=command([('--ro-bind',blank,'/opt/p30')],{})
    result=execute(cmd+['--chdir','/tmp','/opt/p30/bin/python','-IB','-c','import '+module])
    check(result.returncode==1 and ("No module named '"+module+"'").encode() in result.stderr,'module did not fail')
    return dict(probe=module,exit_code=result.returncode,blocked=1)

def execute_trial(kit,output):
    output.mkdir(mode=0o700)
    with TemporaryDirectory(dir=output.parent) as tmp:
        temp=Path(tmp)
        blank=temp/'new'
        seed(kit,blank)
        probes=[missing(blank,temp,'numpy')]
        installed=install(kit,blank)
        check(len(installed)==53,'installation count')
        emit(output/'安装结果.csv',sorted(installed,key=lambda r:r['name'].lower()))
        for module in ('langgraph','onnxruntime'):
            hold=blank/'lib/python3.11/site-packages'/module
            hold.rename(temp/module)
            try:probes.append(missing(blank,temp,module))
            finally:(temp/module).rename(hold)
        emit(output/'缺件.csv',probes)
        print('blocked',len(probes),flush=True)
        trial(kit,blank,output/'无原环境.json')
        result=json.loads((output/'无原环境.json').read_text())
        check(result['acceptance']==ACCEPT and result['checksums']['trace']==TRACE,'unexpected output')
    print('MATCH fresh runtime',flush=True)

if __name__=='__main__':
    os.umask(0o077)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:3])
    execute_trial(*map(lambda s:Path(s).absolute(),sys.argv[1:]))
