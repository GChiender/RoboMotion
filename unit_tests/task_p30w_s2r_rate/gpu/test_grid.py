from s2r_rate.gpu_grid import grid
import unittest
import torch
from s2r_contact.rgb_kernel import Fuse

class Grid(unittest.TestCase):
    def test_four_levels(self):
        torch.manual_seed(183)
        fold=Fuse()
        for h,b,q in [(40,32,3825),(56,16,224)]:
            x=[torch.randn(b,32,h//d,(72 if h==40 else 48)//d,device='cuda') for d in [1,2,4,8]]
            g=[torch.randn(b,q,4,2,device='cuda') for _ in x]
            g[0][:,0,:,:]=torch.tensor([[0.,0.],[-1.,.7],[1.,-1.],[20.,-20.]],device='cuda')
            v=[torch.nn.functional.grid_sample(a,xy,align_corners=False) for a,xy in zip(x,g)]
            w=torch.rand(b,1,q,16,device='cuda')
            reference=fold(*v,w)
            got=grid(x,g,w)
            torch.testing.assert_close(got,reference,rtol=0,atol=0,equal_nan=True)

    def test_geometry(self):
        x=[torch.zeros(1,32,7,8,device='cuda')]*4
        g=[torch.zeros(1,2,4,2,device='cuda')]*4
        with self.assertRaisesRegex(ValueError,'geometry'):
            grid(x,g,torch.ones(1,1,2,16,device='cuda'))

    def test_storage_type(self):
        x=[torch.zeros(1,32,40>>k,72>>k,device='cuda') for k in range(4)]
        g=[torch.zeros(1,2,4,2,dtype=torch.float16,device='cuda')]*4
        with self.assertRaisesRegex(ValueError,'layout'):
            grid(x,g,torch.ones(1,1,2,16,device='cuda'))

    def test_misaligned_queries(self):
        x=[torch.zeros(1,32,40>>k,72>>k,device='cuda') for k in range(4)]
        g=[torch.zeros(1,3,4,2,device='cuda')]*4
        with self.assertRaisesRegex(ValueError,'dimensions'):
            grid(x,g,torch.ones(1,1,2,16,device='cuda'))
