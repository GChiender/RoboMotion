import unittest
import numpy as np
from s2r_firstdiv.long_score import equal,earliest,hits
class Group(unittest.TestCase):
    def setUp(self):
        self.rows=[dict(clip=k,tilt=v) for k,v in zip(('CL2','CL3','CR1','CR2'),range(4))]
        self.times=[dict(signal=k,axis=a,first=v) for k,a,v in [('hip','FR','70'),('gyro','x',''),('calf','RL','70'),('pitch','y','90')]]
    def test_group(self):
        self.assertAlmostEqual(equal(self.rows,'tilt'),np.sqrt(3.5))
    def test_missing(self):
        with self.assertRaises(ValueError):equal(self.rows[:3],'tilt')
    def test_repeat(self):
        with self.assertRaises(ValueError):equal(self.rows+[self.rows[0]],'tilt')
    def test_nan(self):
        self.rows[-1]['tilt']='nan'
        with self.assertRaises(ValueError):equal(self.rows,'tilt')
    def test_tie(self):
        self.assertEqual(earliest(self.times,'first'),(70.,'calf_RL|hip_FR'))
    def test_empty(self):
        self.assertEqual(earliest(self.times[1:2],'first'),(None,''))
    def test_zero_ms(self):
        self.assertEqual(hits([dict(contact_ms=v) for v in ('','0',1,None)]),2)
