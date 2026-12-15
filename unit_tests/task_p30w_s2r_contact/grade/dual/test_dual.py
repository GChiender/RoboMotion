import unittest

class DualFit(unittest.TestCase):
    def test_only_worst_then_effort(self):
        from s2r_contact.grade_dual import pick
        def result(gain,a,b,brake):
            return dict(kd=gain,sr9=a,fit1=b,peak_Nm=brake)
        self.assertEqual(pick([result(6,7,6,2),result(8,6,8,5),result(10,7,7,12)]),10)
        self.assertEqual(pick([result(6,7,6,7),result(8,6,8,5),result(10,6,6,9)]),8)

class MotionDiagnosis(unittest.TestCase):
    def test_relative_velocity(self):
        import numpy as np
        from s2r_contact.grade_dual_check import motion
        plant=np.zeros((3,45))
        plant[:,7:9]=[.003,.004]
        contacts=np.zeros((3,4,3))
        contacts[2,:,0]=.04*.003
        e=motion(plant,contacts,1)
        self.assertAlmostEqual(e['base_mm_s'],5)
        self.assertAlmostEqual(e['wheels_mm_s'],3)
        self.assertAlmostEqual(e['relative_mm_s'],4)
