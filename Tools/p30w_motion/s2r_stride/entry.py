"""Offline historical timing contrasts. No writes to simulation or real command streams."""
from pathlib import Path
import sys
import numpy as np
from s2r_pivot.free import source,CHECK,require,MS,sha
from s2r_contact import policy_clock as pc,policy,policy_forecast as pf
from s2r_contact.policy_closed import cycle
from s2r_cycle import policy_rebuild as prev
from s2r_cycle.reclock import PHASE
from s2r_response import clocks
from s2r_passage.ground_raw import D,PINS
from s2r_sweep.seeded import direction
from s2r_sweep.clock_review import table
from .entry_math import timeline,partitions,period
from .context import write

HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_stride/entry'
STEP=10*MS
BASE=1450000

def get():
    pc.WORK=HERE
    key,r,a,_=next(source(CHECK))
    o=int(a['t'][0])
    shape=clocks.choose(clocks.prefix(key,r,o-1750*MS))
    prior=clocks.choose(clocks.prefix(key,r,o))
    require((shape['joint'],shape['imu'],shape['hits'],prior['hits'])==(0,1,45,0),'prefix')
    tt=r['raw_target_send_ns'];u=r['raw_target']
    i,j=tt.searchsorted([o-2200*MS,a['t'][-1]])
    ix=prev.ticks(u[i:j])+i
    at=(ix-ix[0])//5
    ts=tt[ix]
    times=tt[np.arange(ix[0],ix[-1]+1,5)]
    np.testing.assert_array_equal(times[at],ts)
    ticks=np.rint((times-o-PHASE)/STEP).astype(np.int64)
    nominal=o+PHASE+STEP*ticks
    require(np.max(abs(times-nominal))<MS and np.all(np.diff(ticks)==1),'clock')
    order=[list(r['joint_names']).index(n) for n in a['names']]
    truth=u[ix][:,order,:6]
    walk=truth[:,12,4]==3
    require(np.all(truth[:,12:,4]==np.where(walk[:,None],3.,5.)),'wheel modes')
    j0=prev.prior(r['send_ns'],ts,0,6*MS)
    i0=prev.prior(r['raw_imu_send_ns'],ts,1,16*MS)
    def inputs(js,gs):
        j=j0-js;k=i0-gs
        require(np.all((ts>r['send_ns'][j])&(ts>r['raw_imu_send_ns'][k])),'future')
        imu=r['raw_imu'][k]
        return pf.Inputs(imu[:,3:6],-direction(imu[:,6:10]),r['q'][j][:,order],r['dq'][j][:,order],u[ix-1][:,order,:6])
    return (o,shape,prior,r['cmd_t'],r['cmd'],times,ticks,nominal,ts,at,truth,walk,inputs,
            ts-r['send_ns'][j0],ts-r['raw_imu_send_ns'][i0])


def main(dest):
    o,safe,old,t,cmd,times,slot,nom,ts,at,truth,walk,inputs,agej,agei=get()
    dest.mkdir()
    hist=(ts>=o-1750*MS)&(ts<o-600*MS)
    pre=(ts>=o-1000*MS)&(ts<o-100*MS)
    tail=(ts>=o-600*MS)&(ts<o)
    body=(ts>=o)
    splits=dict(seed=hist,prefix=pre,late=tail,body=body)
    require(pre.sum()==45 and body.sum()==2612,'evaluation length')
    # Values before the requested start establish policy observation history only.
    xx=inputs(0,0)
    def compare(shaped,mask,obs=xx):
        n=mask.sum()
        inp=pf.Inputs(*(x[:n] for x in obs))
        y=pf.predict(inp,walk[:n],shaped[at[:n]],np.ones(n,bool))
        error=y-truth[:n]
        return policy.matches(error),prev.active(error)
    def profile(query,guard):
        ix=timeline(t,query,guard)
        require(np.all(t[ix]<times[:len(ix)]),'future request')
        shaped=pc.smooth(cmd[ix],True)
        mode,fire=cycle(shaped)
        return ix,shaped,mode,fire
    limits=dict(seed=(o-1750*MS,o-600*MS),prefix=(o-1000*MS,o-100*MS),
                late=(o-600*MS,o),body=(o,ts[-1]+1))
    observed=np.zeros(len(times),bool)
    observed[at]=True
    rows=[];stage=[];edges=[];frames=[];alternate=[];changes=[]
    all_ticks=np.ones(len(ts),bool)
    controls={'board':times,'grid':nom}
    # Evaluate the fixed guard intervals over the pre-motion clock only.
    before=ts<o-100*MS
    for clock,query in controls.items():
        cut=query[:at[before][-1]+1]
        for lo,hi in partitions(t,cmd,cut):
            ix,shaped,mode,fire=profile(cut,lo)
            np.testing.assert_array_equal(cmd[ix],cmd[timeline(t,cut,hi)])
            good,delta=compare(shaped,before)
            scores=prev.score(delta[pre[before]])
            rows.append(dict(clock=clock,lo_ns=lo,hi_ns=hi,n=scores['n'],hits=scores['hits'],
                       leg_rad=scores['leg_rad'],wheel_rad_s=scores['wheel_rad_s'],
                       walk_match=int(np.all(mode[at[pre]]==walk[pre]))))
    # Diagnostic anchors from exploratory misses. Never part of the production profile.
    first,second=-150,-90
    repeat=period(slot,first,second)
    guard=lambda idx:np.where(idx,2000000,BASE)
    profiles={'original':BASE,'constant1470':1470000,'constant1500':1500000,
              'first_only':guard(slot==first),'first_two':guard((slot==first)|(slot==second)),
              'from_two':guard(repeat)}
    actual=np.flatnonzero(np.diff(walk))+1
    require(len(actual)==10,'actual switch count')
    for clock,query in controls.items():
        ix0=timeline(t,query,BASE)
        for label,delay in profiles.items():
            ix,z,mode,fire=profile(query,delay)
            ok,delta=compare(z,all_ticks)
            meta=dict(clock=clock,variant=label)
            for name,mask in splits.items():
                score=prev.score(delta[mask])
                lo,hi=limits[name]
                slotmask=(times>=lo)&(times<hi)
                stage.append(dict(**meta,part=name,n=score['n'],hits=score['hits'],
                       fire_differences=int(np.sum(slotmask&(observed!=fire))),
                       leg_rad=score['leg_rad'],wheel_rad_s=score['wheel_rad_s'],
                       changed_commands=int((np.any(cmd[ix]!=cmd[ix0],axis=1)&
                         slotmask).sum())))
            # Replace every future input by truncation at three boundaries.
            for limit in [o-600*MS,o,o+5_000*MS]:
                n=times.searchsorted(limit)
                m=t.searchsorted(limit)
                mode_guard=delay[:n] if isinstance(delay,np.ndarray) else delay
                idx=timeline(t[:m],query[:n],mode_guard)
                np.testing.assert_array_equal(pc.smooth(cmd[:m][idx]),z[:n])
            predicted=np.flatnonzero(np.diff(mode))+1
            for edge,(i,j) in enumerate(zip(actual,predicted,strict=True)):
                edges.append(dict(**meta,edge=edge+1,walking=int(walk[i]),
                         actual_ns=ts[i],predicted_ns=query[j],error_slots=slot[j]-slot[at[i]],
                         error_ms=(query[j]-ts[i])/MS,previous_sq=float(z[j-1]@z[j-1]),current_sq=float(z[j]@z[j])))
            if clock!='board':continue
            if label in ('original','from_two'):
                for i in np.flatnonzero((ts>=o-1750*MS)&((ts<o+1000*MS)|~ok)):
                    j=at[i]
                    frames.append(dict(**meta,policy_ns=ts[i],slot=slot[j],observed_walk=int(walk[i]),
                        match=int(ok[i]),command_ns=t[ix[j]],age_us=(ts[i]-t[ix[j]])/1000,
                        x=z[j,0],y=z[j,1],z=z[j,2],leg_abs=abs(delta[i,:12]).max(),
                        wheel_abs=abs(delta[i,12:]).max(),joint_age_us=agej[i]/1000,imu_age_us=agei[i]/1000))
            if label=='from_two':
                fail=np.flatnonzero(body&~ok)
                starts=fail[np.diff(fail,prepend=-10)>1]
                require(len(starts)==2 and len(fail)==10,'residual episodes')
                for i in np.flatnonzero(np.any(np.diff(cmd[ix0],axis=0)!=0,axis=1))+1:
                    changes.append(dict(slot=slot[i],cmd_ns=t[ix0[i]],relative_ms=(t[ix0[i]]-o)/MS,
                        x=cmd[ix0[i],0],y=cmd[ix0[i],1],z=cmd[ix0[i],2],board_age_us=(times[i]-t[ix0[i]])/1000,
                        grid_age_us=(nom[i]-t[ix0[i]])/1000,modified=int(np.any(cmd[ix0[i]]!=cmd[ix[i]])),
                        shifted_cmd_ns=t[ix[i]],original_sq=float(shown[i]@shown[i]),adjusted_sq=float(z[i]@z[i])))
                for scenario in ('frozen','one','two','imu_only','both','age_rule'):
                    selected=np.zeros(len(ts),bool)
                    if scenario=='age_rule':selected=body&(agej<=1700000)
                    elif scenario!='frozen':selected[starts[:1] if scenario=='one' else starts]=True
                    inp=inputs(selected.astype(int)*int(scenario!='imu_only'),selected.astype(int)*int(scenario in ('imu_only','both')))
                    passed,err=compare(z,all_ticks,inp)
                    score=prev.score(err[body])
                    alternate.append(dict(variant=scenario,substitutions=int(selected.sum()),n=score['n'],hits=score['hits'],
                        leg_rad=score['leg_rad'],wheel_rad_s=score['wheel_rad_s'],
                        changes=int(np.sum(body&ok&~passed)),recovered=int(np.sum(body&~ok&passed))))
            elif label=='original':
                shown=z
                score=prev.score(delta[pre])
                np.testing.assert_allclose([old['leg'],old['wheel']],[score['leg_rad'],score['wheel_rad_s']],atol=1e-13)
    for tag,data in [('分段',stage),('时点',frames),('条件',rows),('替代',alternate),('指令',changes),('边沿',edges)]:
        table(dest,tag,data)
    write(dest/'复核.json',dict(board='P30W-C0-HW0D3',series='D12',origin_ns=o,
        scope='historical diagnostic',device=False,adopted=False,threshold=prev.CFG['cutoff_value'],
        seed=safe,initial=old,observed_shifts=[first,second],prior_onnx=prev.HASHES,
        raw=PINS[D/'备份/全场母源.npz'],code={f.name:sha(f) for f in sorted(Path(__file__).parent.glob('entry*.py'))},
        resources={f.name:sha(f) for f in [Path(pc.__file__),Path(pf.__file__),Path(prev.__file__),pc.BRIDGE,pc.LIB,HERE/'plan.md']},
        data={p.name:sha(p) for p in sorted(dest.glob('*.csv'))}))
    print(len(changes),len(rows),len(edges),len(frames),len(alternate),len(stage))

if __name__=='__main__':main(Path(sys.argv[1]))
