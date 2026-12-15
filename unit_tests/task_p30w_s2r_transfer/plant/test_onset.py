import unittest
from s2r_transfer import onset
class Onset(unittest.TestCase):
    def test_score(self):
        self.assertTrue(callable(getattr(onset,'rank',None)))
        def row(pairs,passed=True):
            return dict(scores=dict(sit=dict(passed_axes=16,passed=passed)),early_mse=[.1,.3],
                        edges=dict(release=[dict(joint=n,pair=p) for n,p in zip(onset.calf.NAMES,pairs)]))
        ok=dict(interval_within_4ms=True,real_minus_sim_ms=1)
        bad=dict(interval_within_4ms=False,real_minus_sim_ms=-80)
        ref=[row([ok,ok])]
        self.assertLess(onset.rank(ref,ref),onset.rank([row([ok,bad])],ref))
        self.assertLess(onset.rank([row([bad,bad])],ref),onset.rank([row([ok,None])],ref))
        self.assertIsNone(onset.rank([row([ok,ok],False)],ref))
