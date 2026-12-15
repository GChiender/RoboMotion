import unittest
import torch
from s2r_rate.gpu import specialize

class Probe(unittest.TestCase):
    def test_precompute(self):
        op=torch.fx.symbolic_trace(lambda frame,threshold: frame+threshold.sin())
        t=torch.tensor(0.125)
        new=specialize(op,(torch.ones(5),t))
        self.assertEqual(sum(n.target=='sin' for n in new.graph.nodes),0)
        self.assertEqual(sum(n.target=='sin' for n in op.graph.nodes),1)
        for frame in [torch.rand(5), torch.zeros(5)]:
            torch.testing.assert_close(new(frame,t),op(frame,t),rtol=0,atol=0)

    def test_scratch(self):
        from torch.fx.experimental.proxy_tensor import make_fx
        def scratch(image,empty):
            out=torch.zeros_like(empty)
            out.copy_(image)
            return image*out
        batch=(torch.tensor([1.,2.,3.]),torch.zeros(3))
        op=make_fx(scratch)(*batch)
        new=specialize(op,batch)
        frame=torch.tensor([3.,4.,5.])
        torch.testing.assert_close(new(frame,batch[1]),frame.square(),rtol=0,atol=0)

    def test_scratch_alias(self):
        from torch.fx.experimental.proxy_tensor import make_fx
        def via_alias(image,empty):
            out=torch.zeros_like(empty)
            out[1:].copy_(image[1:])
            return out+1
        example=(torch.tensor([1.,2.,3.]),torch.zeros(3))
        op=make_fx(via_alias)(*example)
        new=specialize(op,example)
        frame=torch.tensor([3.,4.,5.])
        torch.testing.assert_close(new(frame,example[1]),torch.tensor([1.,5.,6.]),rtol=0,atol=0)

    def test_reject_changed_count(self):
        op=torch.fx.symbolic_trace(lambda frame,threshold:frame+threshold)
        with self.assertRaisesRegex(ValueError,'input count'):
            specialize(op,(torch.zeros(3),))

    def test_reject_mutable_input(self):
        from torch.fx.experimental.proxy_tensor import make_fx
        def writes(frame,template):
            template.copy_(frame)
            return template+1
        example=(torch.ones(3), torch.zeros(3))
        op=make_fx(writes)(*example)
        with self.assertRaisesRegex(ValueError,'mutate'):
            specialize(op,example)
