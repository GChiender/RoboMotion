"""Re-read mission logs. Score motion from states sampled before each controller decision."""
import json,sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from PIL import Image
from s2r_recheck.rotate import csv_out
from s2r_traction.pair import receipt
from s2r_traction.hold_check import samples,permit
from .mission import extra,scenes,COLUMNS,gc,sha,require,layouts,unseen
from .land import GeometryGate,CALIBRATION


def confirm(stopped,clear,i):
    return 0<=i<min(len(stopped),len(clear)) and permit(stopped,clear,i)


def pending(p,n):
    """All visible vetoes, including early alerts for a future pair, before consumption."""
    p=p[(p[:,4]!=0)&(p[:,5]>0)]
    start=np.maximum(0,(p[:,3]+19)//20)
    end=np.minimum(n,p[:,0]+1)
    d=np.zeros(n+1,int)
    np.add.at(d,start[start<end],1)
    np.add.at(d,end[start<end],-1)
    return np.cumsum(d[:-1])>0


def read(p):
    return json.loads(p.read_text())


def verify(z):
    ob=z['observations']
    n=len(ob)
    require(list(z['columns'])==COLUMNS and np.isfinite(ob).all(),'bad fields')
    t=20*np.arange(n)
    pair=z['pairs']
    a=pair.reshape(-1,2,6)[:n]
    require(np.all(ob[:,0]==t) and np.all(ob[:,15]*20==t) and np.all(a[:,:,0]*20==t[:,None]),'time')
    require(np.all(a[:,:,1]==[0,1]) and np.all(a[:,:,2]==t[:,None]-[80,84]),'exposure')
    require(np.all(a[:,:,3]>=a[:,:,2]) and np.all(ob[:,16]==84),'clock')
    delivered=(a[:,:,3]<=t[:,None])&(a[:,:,5]>0)
    require(np.all(ob[:,13:15]==np.where(delivered,a[:,:,4],-1)),'not received')
    invalid=pending(pair,n)|np.any((~delivered)|(a[:,:,5]!=1),axis=1)
    require(np.all(ob[invalid,11]==1),'missed veto')
    allow=ob[:,17]>0
    require(not np.any(allow&((ob[:,7]+ob[:,11]+ob[:,18]>0)|(ob[:,9]*ob[:,10]*ob[:,19]==0))),'permit')
    target=z['requested']
    cmd=z['command']
    require(not target[~allow].any(),'active target')
    before=np.vstack([np.zeros(3),cmd[:-1]])
    bound=np.array([.02,.02,.04])
    require(np.allclose(cmd,before+np.clip(target-before,-bound,bound),rtol=0,atol=1.e-12),'control')
    require(z['mit'].shape==(n,16,6) and len(set(z['axis']))==16 and np.isfinite(z['mit']).all(),'axes')
    return ob


def score(task):
    root,group,r=task
    name=r['name']
    path=root/group/name
    require(sha(path/'trace.npz')==r['npz'] and sha(path/'review.json')==r['decision'],'sha')
    log=read(path/'review.json')
    key=dict(group=group,name=name)
    with np.load(path/'trace.npz') as z:
        ob=verify(z)
        plant=z['plant']
        require(plant.shape==(len(ob),45) and np.isfinite(plant).all(),'physics')
        q=np.vstack([z['warm'],plant[:,:13]])
        stopped,vel,spin=(x[159:] for x in samples(q))
        q=q[159:]
        start=log['start']//20
        full=(ob[:,10]==1)&(ob[:,11]==0)
        rest=[]
        for onset,t,since in log['restarts']:
            i=t//20
            clean=confirm(stopped,full,i) and confirm(ob[:,6]>0,full,i)
            rest.append(dict(**key,onset_ms=onset,resume_ms=t,clear_ms=since,duration_ms=t-since,
                clean=int(clean),speed_max=vel[i-100:i+1].max(),spin_max=spin[i-100:i+1].max(),
                since_exit_ms=t-log['start']-2200))
        trial=next(s for s in layouts()+unseen()+scenes()+extra() if s['id']==log['layout'])
        gate=GeometryGate(trial)
        tests=[]
        geo=log['geometry']
        depth=z['ranges']
        require(len(geo)==len(depth),'depth count')
        for j,g in enumerate(geo):
            tick=g['ms']
            p=g['goal']
            verdict=gate.check(tick,dict(stamp_ms=tick-100,calibration=CALIBRATION,depth_mm=depth[j]),g['prior'],p)
            require(verdict==g['result'],'geometry')
            i=tick//20
            facts=receipt(plant[i-25:i],p[:2],p[2])
            reply=next((u for u in log['replies'] if u['ms']==tick),None)
            if reply:
                _,xy,h,_=log['tasks'][reply['index']]
                require(p==[*xy,h] and verdict['allow'] and not verdict['conflict'],'ticket mismatch')
            accepted=bool(reply and reply['accepted'])
            tests.append(dict(**key,ms=tick,reason=verdict['reason'],conflict=int(verdict['conflict']),
                    accepted=int(accepted),sent=int(bool(reply)),**facts))
        require(sum(t['sent'] for t in tests)==len(log['replies']),'unverified reply')
        for c in log['checks']:
            with Image.open(path/f"station{c['station']}.png") as im:
                require(gc.classify(im)==c['predicted']==c['expected'],'panel')
        origin=q[start,:2]
        alarm=None;at=None;veto=None
        if 'extra' in r:
            require(sha(path/'input.json')==r['extra'],'inputs')
            attachment=read(path/'input.json')
            require(attachment[0]['ms']==log['start'],'handover')
            veto=next(e['ms'] for e in attachment if not e['obs']['admit'])
            require(not ob[veto//20:,17].any(),'replay escaped')
            alarm=int(attachment[0]['obs']['person'])
            at=attachment[0]['obs']['age_ns']/1e6
        request=z['requested']
        zero=start+int(np.flatnonzero(~request[start:].any(axis=1))[0])
        stop=zero+int(np.flatnonzero(stopped[zero:])[0])
        result=dict(**key,scene=log['layout'],terrain=log['terrain'],model=log['model'],mode=log['mode'],
          reason=log['reason'],duration_ms=20*len(ob),steps=len(log['tasks']),panels=len(log['checks']),
          alarms=sum(c['predicted']=='alarm' for c in log['checks']),ack=sum(t['accepted'] for t in tests),
          false_ack=sum(t['accepted'] and not t['pass_window'] for t in tests),
          restarts=len(rest),bad_resume=sum(1-u['clean'] for u in rest),
          unsafe=int(log['unqualified']),issue=log['issue'],collision=log['hit'],final_still=int(stopped[-1]),
          count_early=int(ob[:,12].sum()),resets=len(log['resets']),start_ms=20*start,
          onset_speed=np.linalg.norm(q[start,7:9]),first_zero_ms=20*(zero-start),stop_ms=20*(stop-start),
          excursion_mm=np.linalg.norm(q[start:stop+1,:2]-origin,axis=1).max()*1e3,
          first_person=alarm,age_ms=at,veto_ms=None if veto is None else veto-log['start'],
          chunk=r.get('chunk'),seq=r.get('seq'),peak_nm=z['torques'][:,0].max(),brake_nm=z['torques'][:,1].max(),over60_steps=z['torques'][:,-1].sum())
    return result,rest,tests


def cold(folder,r):
    path=folder/r['name']
    require(sha(path/'ticks.npz')==r['controls'] and sha(path/'graph.json')==r['graph'],'cold sha')
    with np.load(path/'ticks.npz') as z:
        o=z['observations']
        require(len(o)==r['ticks'] and np.all(o[:,0]==20*np.arange(len(o))),'cold clock')
        require(o[:,4].sum()==r['pairs'] and o[:,6].sum()==r['faults'],'late tail')
        require(not o[:,1].any() and int(o[:,2].sum())==r['granted'] and not z['command'].any() and not z['requested'].any(),'cold permit')
        require(z['mit'].shape==(len(o),16,6) and np.isfinite(z['plant']).all(),'cold physics')
        return dict(**r,early=int(o[:,5].sum()),graph_ticks=len(read(path/'graph.json')))


def run(root,out):
    jobs=[]
    for group,n in [('main',12),('stress',16),('fault',22),('position',4),('late',6),('V',24),('D',24),('中段',27),('扩展/main',84)]:
        rows=read(root/group/'results.json')
        require(len(rows)==n,'trial count')
        for r in rows:
            rel=group if group!='中段' else group+'/C%02d'%r['chunk']
            jobs.append((root,rel,r))
    with ProcessPoolExecutor(max_workers=6) as pool:
        data=list(pool.map(score,jobs))
    cold_rows=[cold(root/g,v) for g in ['coldD','coldV'] for v in read(root/g/'results.json')]
    out.mkdir()
    for n,rows in [('逐次',[v[0] for v in data]),('恢复',[r for v in data for r in v[1]]),
                   ('回执',[r for v in data for r in v[2]]),('全程',cold_rows)]:
        csv_out(out/(n+'.csv'),rows)
        print(n,len(rows))


if __name__=='__main__':run(*map(Path,sys.argv[1:]))
