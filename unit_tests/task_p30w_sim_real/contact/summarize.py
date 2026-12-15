"""Recheck the SR9 simulation outputs before exporting per-axis evidence."""
import csv
import json
from pathlib import Path
import sys
import numpy as np
from support_gap import onset, deceleration, MS
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'hip'))
from export import phases, read, check, equal, rms, sha, HEADERS

LABEL=dict(sr8='原基线 SR8',shared='后大腿统一半径增量',rear='后大腿独立半径',
           ref_rear='后髋参考角',all='四大腿独立半径',ref_all='四髋参考角',
           rear_half='后大腿独立半径半步长',all_j='四半径与四髋惯量',all_j_half='四半径与四髋惯量半步长',
           ref_all_half='四髋参考角半步长',ref_j='四髋参考角与四髋惯量',ref_j_half='四髋参考角与四髋惯量半步长')
KEY=['窗口','模型代码','条件']
HEAD=dict(HEADERS)
HEAD['小腿分段']=KEY+['来源','卸力前30ms力矩中位Nm','速度0.02首帧ms','速度0.05首帧ms','位移0.0015首帧ms',
                       '40ms内位置最大变化rad','40ms内速度绝对峰值rad/s','40至80ms速度绝对峰值rad/s']
HEAD['后髋减速']=KEY+['来源','后髋','1rad/s以下首帧ms','可观测至ms','末帧时刻ms','末帧位置rad',
                       '300至1200ms位置RMSE rad']
HEAD['仿真接触']=KEY+[n+'大腿首次正法向力ms' for n in ('左前','左后','右前','右后')]+[
    '左前轮首次正法向力ms','左前小腿摩擦首次饱和ms','左前小腿卸力前重力与偏置中位Nm','左前小腿卸力前模拟干摩擦中位Nm',
    '力矩平衡最大残差Nm','0至80ms左前小腿峰速rad/s','去掉前大腿接触后峰速rad/s']


def ms(t):
    return t/MS if t is not None else None


def details(r,v,key,rows):
    t=v['state_ns']-(r['release_ns']-r['anchor_ns'])
    end=1200 if 'late' in r['phases'] else 300
    pre=(t>=-30*MS)&(t<0)
    early=(t>=0)&(t<40*MS)
    mid=(t>=40*MS)&(t<80*MS)
    late=(t>=300*MS)&(t<1200*MS)
    for side,src in [('real','实机'),('sim','仿真')]:
        q=v[side+'_q'][:,2]
        dq=v[side+'_fl_dq']
        tau=v[side+'_fl_tau']
        rows['小腿分段'].append(key+[src,np.median(tau[pre]),ms(onset(t,dq,.02,-1)),
             ms(onset(t,dq,.05,-1)),ms(onset(t,q,.0015,-1)),max(abs(q[early]-np.median(q[pre]))),
             max(abs(dq[early])),max(abs(dq[mid]))])
        for hip,j,sgn,name in [(1,3,-1,'左后'),(3,9,1,'右后')]:
            speed=v[side+'_hip_dq'][:,hip]
            when=deceleration(t,speed,sgn,end)
            err=rms(v['real_q'][late,j]-v['sim_q'][late,j]) if late.any() and side=='sim' else None
            rows['后髋减速'].append(key+[src,name,ms(when),end,ms(t[-1]),v[side+'_q'][-1,j],err])
    f=v['force_ns']
    def hit(flag):
        i=np.flatnonzero(flag&(f>=0))
        return ms(f[i[0]]) if i.size else None
    select=(f>=0)&(f<80*MS)
    balance=max(abs(v['fl_residual_Nm']))
    check(balance<1e-6 and np.all(np.diff(f)>0),key)
    peak=max(abs(v['fl_speed'][select]))
    alternative=None
    if r['condition']=='sr8':
        check(np.all(v['no_front_contact_fl_force']==0),key)
        alternative=max(abs(v['no_front_contact_fl_speed'][select]))
        before=f<=min(hit(x>0)*MS for x in v['normal_N'][:,[0,2]].T)
        equal(v['fl_speed'][before],v['no_front_contact_fl_speed'][before])
    rows['仿真接触'].append(key+[*(hit(col>0) for col in v['normal_N'].T),
       hit(abs(v['fl_dry_Nm'])>=4.5-1e-7),np.median(v['fl_bias_Nm'][f<0]),
       np.median(v['fl_dry_Nm'][f<0]),balance,peak,alternative])


def main(root):
    rows={name:[] for name in HEAD}
    identities={}
    stamps={}
    count=0
    main_hash=sha(root/'index.json')
    for folder,script in [(root,'replay_support.py'),(root/'补充','supplement.py')]:
        index=read(folder/'index.json')
        fixed=read(folder/'fixed.json',index['fixed_sha256'])
        check(sha(HERE/script)==index['code_sha256'],script)
        check(all(h==sha(HERE/k) for k,h in fixed['code'].items()),'calibration code')
        if folder!=root:
            check(fixed['main_hash']==main_hash,'main source')
        for c,profiles in index['table'].items():
            identities.setdefault(c,set())
            stamps.setdefault(c,set())
            for k,h in profiles.items():
                key=[c,k,LABEL[k]]
                path=folder/'curves'/f'{c}-{k}.json'
                r=read(path,h)
                config=fixed['profiles'][k]
                check(r['condition']==k and r['name']==c and not r['window']['issues'] and 'invalid' not in r,key)
                check(r['step_ns']==config['step_ns'] and r['fingerprint']==config['fingerprint'],key)
                identities[c].add((r['anchor_ns'],r['history_sha256'],r['input_sha256'],r['window']['command_sha256']))
                stamps[c].add(k)
                curve=path.with_suffix('.npz')
                check(curve.name==r['curve'] and sha(curve)==r['sha256'],key)
                with np.load(curve,allow_pickle=False) as f:
                    v=dict(f)
                check(all((np.diff(v[n])>0).all() for n in ['state_ns','imu_ns']),key)
                phases(r,v,key,index['joints'],rows)
                if 'release_ns' in r:
                    details(r,v,key,rows)
                count+=1
    check(len(identities)==9 and all(len(s)==1 for s in identities.values()) and
          all(s==set(LABEL) for s in stamps.values()) and count==108,'scope')
    report=dict(main=main_hash,supplement=sha(root/'补充/index.json'),code=sha(Path(__file__)),
          sr8_export=sha(HERE.parent/'hip/export.py'),runs=count,files={})
    for name,lines in rows.items():
        path=root/(name+'.csv')
        check(all(len(x)==len(HEAD[name]) for x in lines),name)
        with path.open('w',encoding='utf-8-sig',newline='') as out:
            csv.writer(out).writerows([HEAD[name],*lines])
        with path.open(encoding='utf-8-sig',newline='') as inp:
            check(len(list(csv.reader(inp)))==len(lines)+1,name)
        report['files'][path.name]=dict(rows=len(lines),sha256=sha(path))
        print(name,len(lines))
    (root/'导出索引.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')


if __name__=='__main__':
    main(Path(sys.argv[1]))
