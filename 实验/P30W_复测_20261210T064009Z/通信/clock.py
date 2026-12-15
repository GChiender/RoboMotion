import time, subprocess, sys,json,shlex
remote="import time,sys\nfor line in sys.stdin: print(time.time_ns(), flush=True)"
with subprocess.Popen(['ssh','-T','-S',sys.argv[1],'-o','BatchMode=yes','-o','ProxyCommand=false','robot.invalid','python3 -u -c '+shlex.quote(remote)],stdin=subprocess.PIPE,stdout=subprocess.PIPE) as p:
    for i in range(int(sys.argv[2])):
        t=time.time_ns()
        p.stdin.write(b'1\n');p.stdin.flush()
        stamp=int(p.stdout.readline())
        end=time.time_ns()
        print(json.dumps([t,stamp,end]),flush=True)
        time.sleep(.04)
    p.stdin.close()
