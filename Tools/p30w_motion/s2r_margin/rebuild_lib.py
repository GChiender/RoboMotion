"""Trusted launcher. No network, raw experiment, source checkout, user home or reference mounts."""
from pathlib import Path
import hashlib,importlib.util,subprocess

HELPER='499b1e3df539c41396538863d2223b740fd6a6aff5c62a1f13c6ae7a796d249a'
LIB=Path('/opt/ros/humble/lib/x86_64-linux-gnu/libruckig.so')
INCLUDE=Path('/opt/ros/humble/include/ruckig')
SCRATCH=Path('unit_tests/task_p30w_s2r_jointloop/phase')


def helper(kit):
    src=kit/'portable.py'
    if src.resolve()!=src or hashlib.sha256(src.read_bytes()).hexdigest()!=HELPER:
        raise ValueError('helper')
    spec=importlib.util.spec_from_file_location('portable',src)
    p=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(p)
    p.VERSION='978b7f76b7e176e5bc66ead26c4cbed53b23682da59deda748b02e3934bf3446'
    p.INDEX='e175c68da509059922428a5c44e08a744b362ac01bd4d51dee553ba1981446d7'
    return p


def launch(p,root,output,code):
    cmd=p.sandbox(root,output)
    pos=cmd.index(str(p.ROOT/p.AGENT))
    p.require(cmd[pos-1]=='--ro-bind' and cmd[pos+1]==cmd[pos],'runtime')
    (root/SCRATCH).mkdir(exist_ok=True,parents=True)
    extensions=['--tmpfs',str(p.ROOT/SCRATCH),'--setenv','TMPDIR','/tmp']
    for src in (LIB,INCLUDE):
        extensions+=['--ro-bind',str(src),str(src)]
    p.require(cmd[-3:]==['-m','s2r_mission.operator','P101'],'launcher')
    return subprocess.run(cmd[:-5]+extensions+cmd[-5:-3]+['-c',code],
        env={'PATH':'/usr/bin:/bin'},capture_output=True,timeout=90)
