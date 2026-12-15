import unittest
from s2r_recheck.recover import authorization, check_route


class Recovery(unittest.TestCase):
    def test_token(self):
        args=['action-a',7,301000]
        token=(*args,303200)
        self.assertTrue(authorization(*args,303200,token,True,301000))
        self.assertFalse(authorization(*args,303200,None,True,301000))
        self.assertFalse(authorization(*args,303200,token,False,301000))
        self.assertFalse(authorization(*args,303200,token,True,302000))
        self.assertFalse(authorization(*args,303200,('action-b',*token[1:]),True,301000))
        self.assertFalse(authorization(*args,303200,('action-a',7,300000,303200),True,301000))

    def test_route(self):
        scene = dict(size=[10,10], start=[1.,1.], boxes=[])
        tasks = [[0,[3.,1.],0.,False],[0,[4.,1.],0.,False]]
        self.assertTrue(check_route(scene,tasks,0,[2.,1.]))
        self.assertFalse(check_route(scene,tasks,0,[2.,1.11]))
        scene['boxes']=[[3.,.8,3.4,2.,1.]]
        self.assertFalse(check_route(scene,tasks,0,[2.,1.]))
