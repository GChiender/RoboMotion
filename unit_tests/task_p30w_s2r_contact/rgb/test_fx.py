import torch,unittest
from torch.fx.experimental.proxy_tensor import make_fx
from s2r_contact.rgb_graph import rewrite,make_op

class Rewrite(unittest.TestCase):
    def test_identity(self):
        w=torch.randn(4,1,93,16,device='cuda')
        a=torch.randn(4,32,93,4,device='cuda')
        def four(a,w):return (torch.stack([a,a+2,a*2,a-1],dim=-2).flatten(-2)*w).sum(-1)
        mod=make_fx(four)(a,w)
        folded,meta=rewrite(mod,(a,w),make_op())
        self.assertEqual(meta['replaced'],1)
        for x in [a,a+1.,a*100]:
            torch.testing.assert_close(four(x,w),folded(x,w),rtol=0,atol=0)
    def test_ineligible(self):
        def fn(x):return x.max(0)
        x=torch.randn(3,3)
        graph,meta=rewrite(make_fx(fn)(x),(x,),make_op())
        self.assertEqual(meta['replaced'],0)
