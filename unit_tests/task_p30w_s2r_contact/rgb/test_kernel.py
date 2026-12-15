import unittest
import torch
from s2r_contact.rgb_kernel import Fuse,reduced
class Reduction(unittest.TestCase):
    def test_mask(self):
        w=torch.ones([2,1,5,16])
        with self.assertRaises(ValueError):reduced([torch.ones([2,3,5,4])]*4,w)
    def test_exact(self):
        fuse=Fuse()
        for n,q in [(4,119),(32,224),(32,3825),(16,3570)]:
            xs=[torch.randn((n,32,q,4),device='cuda') for _ in range(4)]
            weights=torch.randn((n,1,q,16),device='cuda')
            truth=(torch.stack(xs,-2).flatten(-2)*weights).sum(-1)
            out=fuse(*xs,weights)
            torch.testing.assert_close(out,truth,rtol=0,atol=0)
            with self.assertRaises(ValueError):fuse(*xs,weights[:,:,:-1,:])
