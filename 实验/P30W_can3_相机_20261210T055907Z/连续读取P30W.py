#!/usr/bin/python3 -B
"""P30W UE: read-only telemetry, CAN + cameras over a pinned local SSH session."""
import argparse,os,sys,socket,time,signal,subprocess as sp,shutil,tempfile,datetime as dt,json,getpass
from pathlib import Path
import pexpect,ipaddress,re
HERE=Path(__file__).resolve().parent
TOOLS=HERE/'长时工具'
STOP=False
def stop(*_):
 global STOP
 STOP=True
def device():
 host=os.environ['P30_HOST']
 interface=os.environ.get('P30_INTERFACE','eno1')
 route=sp.run(['ip','route','get',host],capture_output=True,text=True)
 if route.returncode or f' dev {interface} ' not in ' '+route.stdout.strip()+' ':return
 if sp.call(['ping','-I',interface,'-c1','-W','0.5',host],stdout=sp.DEVNULL,stderr=sp.DEVNULL)==0:return host
def remote(sock,cmd,timeout=5):
 return sp.run(['ssh','-T','-S',str(sock),'-o','BatchMode=yes','-o','ProxyCommand=false','robot.invalid',cmd],capture_output=True,text=True,timeout=timeout,check=True).stdout.strip()
def login(host,sock,port,secret):
 args=['-M','-N','-S',str(sock),'-L',f'[::1]:{port}:127.0.0.1:7447']
 for opt in ['HostKeyAlias='+host,'UserKnownHostsFile='+os.environ['P30_KNOWN_HOSTS'],'StrictHostKeyChecking=yes','HostKeyAlgorithms=ssh-ed25519','ConnectTimeout=4','ServerAliveInterval=4','ServerAliveCountMax=3','NumberOfPasswordPrompts=1','ExitOnForwardFailure=yes','PermitLocalCommand=yes','LocalCommand=echo P30W-SSH-OK']:
  args+=['-o',opt]
 args.append(os.environ['P30_USER']+'@'+host)
 child=pexpect.spawn('/usr/bin/ssh',args,encoding='utf-8',echo=False,timeout=12)
 try:
  k=child.expect(['P30W-SSH-OK','(?i)password:',pexpect.EOF])
  if k==1:
   if not secret:secret=getpass.getpass('请输入 P30W 的 SSH 密码（仅本进程保留） ')
   child.sendline(secret)
   k=child.expect(['P30W-SSH-OK',pexpect.EOF])
  if k!=0:
   if 'Permission denied' in child.before or 'HOST IDENTIFICATION' in child.before or 'Host key verification failed' in child.before:raise SystemExit('设备指纹或登录信息不符，已停止。')
   raise ConnectionError('SSH disconnected')
  if remote(sock,'hostname')!=os.environ['P30_DEVICE_NAME']:raise SystemExit('设备型号不符')
  return child,secret
 except BaseException:
  child.close(force=True);raise
def main():
 ap=argparse.ArgumentParser(description='P30W 有线长时记录。首次按主机指纹连接，可在重复连接时复用当前进程的密码。')
 ap.add_argument('destination',type=Path,help='全新的本机输出目录')
 ap.add_argument('--seconds',type=int,default=0,help='0 表示持续到手动停止')
 ap.add_argument('--fps',type=int,choices=[0,5,10,15,30],default=5,help='每路相机请求的帧率，0 关闭相机')
 ap.add_argument('--segment',type=int,default=20,help='遥测段时长，2 到 60 秒')
 a=ap.parse_args()
 if a.seconds<0 or not 2<=a.segment<=60:ap.error('时间参数不在范围内')
 for name in ('P30_HOST','P30_USER','P30_KNOWN_HOSTS','P30_DEVICE_NAME'):
  if not os.environ.get(name,'').strip():ap.error(f'请配置环境变量 {name}')
 try:ipaddress.ip_address(os.environ['P30_HOST'])
 except ValueError:ap.error('P30_HOST 需要使用设备 IP 地址')
 if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]*',os.environ['P30_USER']):ap.error('请核对 P30_USER')
 if not Path(os.environ['P30_KNOWN_HOSTS']).is_file():ap.error('P30_KNOWN_HOSTS 需要指向已核验的主机指纹文件')
 dest=a.destination.resolve()
 if dest.exists():ap.error('目标已存在，拒绝覆盖')
 os.umask(0o077);dest.mkdir(parents=True)
 if os.environ.get('P30_SDK'):os.environ['PYTHONPATH']=os.environ['P30_SDK']
 sp.run(['/usr/bin/python3','-B','-c','import zenoh'],check=True)
 for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,stop)
 def event(msg):
  with (dest/'events.log').open('a') as f:print(dt.datetime.now().astimezone().isoformat(),msg,file=f)
  print(msg,flush=True)
 with socket.socket(socket.AF_INET6) as s:
  s.bind(('::1',0));port=s.getsockname()[1]
 with tempfile.TemporaryDirectory(prefix='p30w-') as tmp:
  sock=Path(tmp)/'ctl';agent=None;secret=None;workers={};end=float('inf');result=0
  try:
   while not STOP and time.monotonic()<end:
    if shutil.disk_usage(dest).free<2*1024**3:
     event('本机剩余空间不足 2 GiB，正在收尾。');result=2;break
    if agent is None or not agent.isalive():
     if agent is not None:
      agent.close(force=True);agent=None;event('SSH 中断，等待重连，空档不补帧。')
     host=device()
     if not host:time.sleep(1);continue
     try:
      sock.unlink(missing_ok=True)
      agent,secret=login(host,sock,port,secret)
     except (ConnectionError,pexpect.TIMEOUT,sp.SubprocessError,OSError) as e:
      event('等待直连网口恢复 '+type(e).__name__);time.sleep(2);continue
     event('已核对 P30W 主机身份，连接 '+host)
    if not workers:
     if a.seconds:end=time.monotonic()+a.seconds
     jobs=[('telemetry',[f'[::1]:{port}',str(dest/'telemetry'),str(a.seconds),str(a.segment)]),('can_stream',[str(sock),str(dest/'can'),str(a.seconds)])]
     if a.fps:jobs.append(('camera_stream',[str(sock),str(dest/'video'),str(a.seconds),'--fps',str(a.fps)]))
     for name,opts in jobs:
      with (dest/(name+'.log')).open('wb') as logfile:
       workers[name]=sp.Popen(['/usr/bin/python3','-B',str(TOOLS/(name+'.py')),*opts],stdout=logfile,stderr=sp.STDOUT,start_new_session=True)
     event('正在记录到 '+str(dest)+'，按 Ctrl+C 停止。')
    if any(p.poll() is not None for p in workers.values()) and time.monotonic()+.5<end:
     event('记录进程提前结束，请检查本次日志。');result=2;break
    time.sleep(.25)
  finally:
   for p in workers.values():
    if p.poll() is None:p.terminate()
   for p in workers.values():
    try:p.wait(timeout=15)
    except sp.TimeoutExpired:p.kill();p.wait();result=2
   if agent is not None:agent.close(force=True)
   codes={name:p.returncode for name,p in workers.items()}
   event('采集已停止 '+json.dumps(codes))
   if not codes or any(codes.values()):result=2
  return result
if __name__=='__main__':sys.exit(main())
