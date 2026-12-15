"""Verify the delivered tables, summarize coverage and diagnostic minima."""
from pathlib import Path
import sys,hashlib,json,csv
import numpy as np
from s2r_vantage.contact_roll import versions_now
from s2r_vantage.contact_grid import GRID,BASE,settings
from s2r_detour.drive_fit import require
root=Path(__file__).resolve().parent
p=root/'正式'


def read(name):
    with (p/(name+'.csv')).open(encoding='utf-8-sig') as fd:return list(csv.DictReader(fd))


def stats():
    info=json.loads((p/'回执.json').read_text())
    cfg=json.loads((p/'开发冻结.json').read_text())
    require(cfg['versions']==versions_now(),'unexpected version')
    for file,key in info['hashes'].items():
        require(hashlib.sha256((p/file).read_bytes()).hexdigest()==key,file)
    for title,counts in [('开发',[128,2432,1536,4608]),('复查',[128,2432,1536,4608])]:
        for name,count in zip(('转向','分轴','接触','时移'),counts):
            require(len(read(title+name))==count,'rows')
        for r in read(title+'转向'):
            with np.load(p/(r['case']+'.npz')) as item:
                delta=item['v'+r['given']+'_'+r['slot']]-item['measured']
                np.testing.assert_allclose(np.sqrt(np.mean(delta**2)),float(r['wheel']),atol=1e-10)
                np.testing.assert_allclose(np.sqrt(np.mean(delta**2,axis=0)),
                                        [float(r[k]) for k in ('FL','FR','RL','RR')],atol=1e-10)
    groups=read('组间')
    require(len(groups)==64 and len(read('可辨识性'))==200 and len(read('左后重点'))==256,'summary rows')
    for r in groups:
        if r['slot'] in ('0','11'):
            print('scores',r['group'],r['given'],r['slot'],*(round(float(r[key]),6) for key in
               ['wheel','RL50','RL','RR','FL','FR','gyro','leg','mit','leg_ok','wheel_ok','gyro_ok','worst_wheel']))
    for r in read('可辨识性'):
        if r['case']==r['wheel_axis']=='all':
            print('profile',r['group'],r['given'],r['step_mu'],*(round(float(r[key]),7)
                for key in ('rms_mu','rms_F','cosine','condition','joint_low','joint_high','effect_free')))
    for case in ('D1R','D2R'):
        for given in '01':
            a=[r for r in read('左后重点') if r['case']==case and r['given']==given]
            print('range',case,given)
            for key in ('loss_gap','wide_gap','best_shift_gap','near_limit','utilization','sim_contact','sim_N'):
                vals=[float(r[key]) for r in a]
                print(' ',key,min(vals),max(vals))
    print('diff',[(r['case'],r['slot'],round(float(r['wheel']),6)) for r in read('复查转向') if r['given']=='0' and r['slot'] in ('0','11')])
    print('closure',info['balance_max'])
    print('validated',len(info['hashes']))

if __name__=='__main__':stats()
