import unittest
from math import pi
from s2r_jointloop.sight import observe,image,interpret


class Sight(unittest.TestCase):
    def test_front(self):
        self.assertEqual(interpret(image((2.,2.,0.),(3.,2.),0,False)),1)
        self.assertEqual(interpret(image((2.,2.,0.),(3.,2.),1,False)),0)
        self.assertEqual(interpret(image((2.,2.,pi),(3.,2.),1,False)),1)
    def test_no_object(self):
        self.assertEqual(interpret(image((0.,0.,0.),None,0,True)),2)
        self.assertEqual(interpret(image((0.,0.,0.),None,0,False)),0)
    def test_blind(self):
        self.assertEqual(interpret(image((2.,2.,0.),(2.,4.),0,False)),0)
        self.assertEqual(interpret(image((2.,2.,0.),(2.,4.),1,False)),0)
    def test_independent(self):
        self.assertTrue(observe((2.,2.,0.),None))
        self.assertFalse(observe((2.,2.,0.),(3.2,2.)))
        self.assertTrue(observe((2.,2.,0.),(3.2,3.)))
