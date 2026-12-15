"""Independent numerical checks of compact evidence. Never reads live inputs."""
from pathlib import Path
import json,sys,csv,hashlib
import numpy as np


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def check(root,prev,raw,prior):
    logs=json.loads((root/'实录/clocks.json').read_text())
    regular=list(csv.DictReader((root/'等间隔/等间隔汇总.csv').open(encoding='utf-8-sig')))
    initial=list(csv.DictReader((root/'实录/初值对照.csv').open(encoding='utf-8-sig')))
    frozen=json.loads((root/'真值核对/freeze.json').read_text())
    assert frozen['tau']=={'leak':.5,'mix':.5}
    sources=json.loads((prior/'转向输入/inputs.json').read_text())['data']
    digest={}
    n=0;positions=0;start_count=0;max_diff=0
    moments={(g,n,m):[] for g in ('C','D1','D2') for n in (16,100) for m in ('zero','leak','z')}
    for info in logs:
        k=info['source'];g=k[0] if k[0]=='C' else k[:2]
        p=prev/sources[k]['source'] if g=='C' else raw
        assert sha(p)==info['source_sha256']
        z=dict(np.load(root/'实录'/(k+'.npz')))
        a=dict(np.load(p));x=dict(np.load(prior/'转向输入'/(k+'.npz')))
        if g=='C':t,rx,im=a['raw_imu_send_ns'],a['raw_imu_mono_ns'],a['raw_imu']
        else:t,rx,im=a['imu_board_ns'],a['imu_host_mono_ns'],a['imu']
        np.testing.assert_array_equal(z['t'],x['t'])
        ix=t.searchsorted(z['imu_t'])
        assert np.all(t[ix]<=x['t']) and np.all(rx[ix]<=x['hs'])
        assert np.all((t[ix+1]>x['t'])|(rx[ix+1]>x['hs']))
        start=info['anchor']
        j=t.searchsorted(start)-1
        assert np.all(ix>=j)
        quat=im[:,6:10]/np.linalg.norm(im[:,6:10],axis=1,keepdims=True)
        def rot(v,direction):
            axis=direction*quat[:,:3]
            delta=2*np.cross(axis,v)
            return v+quat[:,3:4]*delta+np.cross(axis,delta)
        static=(t>=start-600000000)&(t<start)
        bias=(im[:,:3]-rot([0.,0.,9.81],-1))[static].mean(0)
        np.testing.assert_allclose(info['bias'],bias,rtol=0,atol=1.e-12)
        a=rot(im[:,:3]-bias,1)-[0.,0.,9.81]
        vel=np.zeros_like(a)
        for i in range(j+1,ix[-1]+1):
            coeff=np.exp(-(t[i]-t[i-1])/500000000.)
            vel[i]=coeff*vel[i-1]+.25*(1-coeff)*(a[i]+a[i-1])
        err=np.max(abs(vel[ix]-z['leak']))
        assert err<1.e-12
        max_diff=max(max_diff,err)
        np.testing.assert_array_equal(z['z'],z['leak']*[0,0,1])
        n+=len(ix);positions+=len(z['starts']);start_count+=len(set(z['starts'][:,2]))
        old=dict(np.load(prior/'平动初值'/(k+'.npz')))
        np.testing.assert_array_equal(z['logs'][:,0],old['logs'][:,0])
        np.testing.assert_allclose(z['logs'][:,1],old['logs'][:,4],atol=1.e-10,rtol=0.)
        for r in initial:
            if r['group']!=k:continue
            sel=z['starts'][:,1]==int(r['load'])
            assert sel.sum()==int(r['n'])
            rmse=np.mean(z['logs'][sel,list(z['modes']).index(r['mode']),3:]**2)**.5
            np.testing.assert_allclose(rmse,float(r['target']),rtol=0.,atol=1.e-12)
        for steps in (16,100):
            y=dict(np.load(root/'等间隔'/(k+'_'+str(steps)+'.npz')))
            expected=np.arange(0,len(ix)-steps,steps)
            np.testing.assert_array_equal(y['indices'],expected)
            for m in ['zero','leak','z']:
                np.testing.assert_array_equal(y[m+'_initial_xyz_rate'],z[m][expected])
                moments[g,steps,m].append(y[m+'_q_or_v_error'][:,3::4])
    for r in regular:
        samples=np.concatenate(moments[r['group'],int(r['steps']),r['method']])
        assert len(samples)==int(r['steps'])*int(r['windows'])
        np.testing.assert_allclose(np.mean(samples**2)**.5,float(r['wheel']),rtol=0.,atol=1.e-12)
    for g in (1,2):
        z=dict(np.load(root/'真值核对'/f'观测{g}.npz'))
        raw=dict(np.load(root/'仿真'/f'sim{g}.npz'))
        np.testing.assert_array_equal(raw['vt'][raw['t'].searchsorted(z['t'])],z['truth'])
        for r in csv.DictReader((root/'真值核对/仿真误差.csv').open(encoding='utf-8-sig')):
            if int(r['group'])!=g or r['side']!='LR':continue
            m=r['method'].replace('0.5','')
            if m not in z:continue
            val=np.mean(np.sum((z[m]-z['truth'])[z['center']]**2,axis=1))**.5
            np.testing.assert_allclose(val,float(r['rmse']),rtol=0.,atol=1.e-12)
    return dict(real_frames=n,initial_rows=positions,unique_starts=start_count,max_velocity_difference=max_diff,
                windows16=sum(len(np.concatenate(v))//16 for (g,n,m),v in moments.items() if n==16 and m=='zero'),
                windows100=sum(len(np.concatenate(v))//100 for (g,n,m),v in moments.items() if n==100 and m=='zero'))


if __name__=='__main__':print(json.dumps(check(*map(Path,sys.argv[1:])),indent=2))
