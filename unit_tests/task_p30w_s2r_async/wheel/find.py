from s2r_async.wheel_run import *
inputs=tuple(map(Path,sys.argv[1:-1]))
old=Path(sys.argv[-1])
for n in TRAIN:
 raw,b=s.state.source(inputs,n)
 for side in range(1+int(n=='D1')):
    tag=s.a.signed(n,side)
    ref=reference(old,tag)
    order=b['order'].argsort()
    resets=[s.Reset(),s.Reset()]
    for j,i in enumerate(s.windows(b['board'],*b['edges'][side])):
        at=int(b['board'][i])
        obs,clock,ss,ff=closed(raw,at,int(b['edges'][0,0]),order,i,resets)
        if not np.array_equal(ss[0],ref['sr9_sim'][j]):
            print(tag,j,i,clock,ss[2][:3], (ref['sr9_ticks'][j,:3]-at)/1e6)
            print('mit',np.max(abs(ss[1]-ref['sr9_mit'][j]),axis=(1,2)))
            print('sim',np.max(abs(ss[0]-ref['sr9_sim'][j]),axis=(1,)))
            print('fire',ref['sr9_fire'][j])
            break
