import unittest
import numpy as np
from pathlib import Path
from s2r_settle.onset_run import prefix,run_sim,full,load,read,history,b,tune,MS


class Prefix(unittest.TestCase):
    def test_inject_future(self):
        lab=(Path.home() / 'Workspace/RoboDog/实验')
        src=lab/'P30W_仿真训练/手动双向三圈_20261212T100859Z/原厂策略闭环'
        old=src/'轮轴响应01/转向输入'
        prev=lab/'P30W_运动采集/步控_20261212T022002_376950376Z/离线仿真/跨场同指令验证_01/输入'
        meta=load(old/'inputs.json')['data']
        bot,par=tune.make([1.,.015,.05,.45,5.5],tune.BASE)
        for name in ('CL2','CR2'):
            with self.subTest(turn=name):
                d,_=history.convert(prev/meta[name]['source'])
                _,x=full.data(meta,name,None,prev,b.load(old,'D1L')['R'])
                mit=int(next(r['mit_ns'] for r in read(src/'边沿时标01/起转128.csv') if r['turn']==name))
                i=x['t'].searchsorted(mit-100*MS,'right')-1
                a=x['t'][i]
                def simulate():
                    v=prefix(d,x,i,bot)
                    self.assertTrue(v['quiet'])
                    logs,out=run_sim(x,i,mit,100,bot,par,v,'rr6_combine')
                    self.assertLess(abs(logs['start_n']-logs['weight_n']),.01)
                    return out
                before=simulate()
                for k,clock in [('state','t'),('imu','tu')]:
                    x[k][x[clock]>a]=np.nan
                    d[k][d[k+'_board_ns']>a]=np.nan
                after=simulate()
                for key in before:
                    np.testing.assert_array_equal(before[key],after[key])
