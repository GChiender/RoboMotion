import unittest
import numpy as np
from s2r_corridor.bias_pressure import decompose

class Pressure(unittest.TestCase):
    def test_exclusive_20ms(self):
        t=np.arange(-3180,1000,20)
        world=np.ones((len(t),2))*.03
        world[t>=0,0]=.06
        noise=np.zeros_like(world)
        noise[t==0,0]=.5
        extra=np.zeros_like(world)
        extra[t>0,1]=.02
        np.testing.assert_allclose(decompose(t,world,noise,extra,400),[[12,0],[0,0],[0,8]],atol=1.e-10)

if __name__=='__main__':unittest.main()
