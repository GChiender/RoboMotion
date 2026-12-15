import socket,struct,time,select,sys
if not hasattr(socket,'AF_CAN'):raise SystemExit('no CAN support')
socks={}
for dev in ['can2','can3']:
 s=socket.socket(socket.AF_CAN,socket.SOCK_RAW,socket.CAN_RAW)
 s.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_FD_FRAMES,1)
 s.setsockopt(socket.SOL_CAN_RAW,socket.CAN_RAW_ERR_FILTER,struct.pack('=I',0x1fffffff))
 s.setsockopt(socket.SOL_SOCKET,35,1)
 s.setsockopt(socket.SOL_SOCKET,40,1)
 s.setsockopt(socket.SOL_SOCKET,socket.SO_RCVBUF,512*1024)
 s.bind((dev,))
 socks[s]=dev
start=time.monotonic();end=start+4
while time.monotonic()<end:
 for s in select.select(list(socks),[],[],0.04)[0]:
  fr,meta,flags,addr=s.recvmsg(72,128)
  if len(fr) not in [16,72]:continue
  ns=0;drops=0
  for level,t,b in meta:
   if level==socket.SOL_SOCKET and t==35:
    sec,nsec=struct.unpack('=qq',b);ns=sec*1000000000+nsec
   if level==socket.SOL_SOCKET and t==40:drops=struct.unpack('=I',b)[0]
  canid,length,fdflag=struct.unpack_from('=IBB',fr)
  kind='err' if canid&0x20000000 else 'tx' if flags&socket.MSG_DONTROUTE else 'rx'
  print(ns,socks[s],kind,hex(canid),length,fdflag,drops,fr[8:8+length].hex())
for s in socks:s.close()
