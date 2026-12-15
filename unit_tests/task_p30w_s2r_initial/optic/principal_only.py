"""Negative control, mimic the limited output range of a ±180° orientation reference."""
import sys,unittest
from unittest.mock import patch
from s2r_initial import optic_score
from test_op import TestScore
normal=optic_score.heading
def principal(q):
    return (normal(q)+180)%360-180
with patch.object(optic_score,'heading',principal):
    result=unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite([TestScore('test_unwrap_signed')]))
sys.exit(0 if len(result.failures)==1 and not result.errors else 1)
