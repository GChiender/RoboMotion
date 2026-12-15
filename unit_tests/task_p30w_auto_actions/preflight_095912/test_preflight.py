import unittest
import importlib.util
from pathlib import Path

spec=importlib.util.spec_from_file_location("preflight_095912",Path(__file__).with_name("preflight.py"))
pf=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pf)


class Check(unittest.TestCase):
    def test_any_axis(self):
        proof=pf.CommandProof()
        proof.add(1,1,101,201,(0.,-0.,0.))
        proof.add(1,2,102,202,(-.3,0.,0.))
        proof.add(2,1,103,203,(0.,1e-12,-.7))
        result=proof.finish()
        self.assertEqual(result["per_axis_nonzero"],[1,1,1])
        self.assertEqual(result["nonzero_packets"],2)
        self.assertEqual(result["first_nonzero"]["line"],2)
        self.assertEqual(result["last_nonzero"]["shard"],2)
        self.assertEqual(result["max_abs"],[.3,1e-12,.7])

    def test_boundary_60(self):
        bounds=dict(board_host_bounds_ns=[[5,60_000_000_005],[100,60_000_000_100]],
                    longest_ns=60_000_000_000,tail_ns=1,has_60s=True)
        self.assertEqual(pf.summarize_window(bounds,0)["longest_s"],60)
        bounds["longest_ns"]-=1
        with self.assertRaises(ValueError):
            pf.summarize_window(bounds,0)

    def test_no_usable_window(self):
        bounds=dict(board_host_bounds_ns=None,longest_ns=0,tail_ns=0,has_60s=False)
        self.assertIsNone(pf.summarize_window(bounds,0)["host_offsets_s"])
