"""A two-pair fixture for falsification of the archival pixel checks."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
from PIL import Image
from s2r_split.rear import mean2
from s2r_sameworld.pixels import audit, reference2, MS


class TestCamera(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory(dir=Path(__file__).parent)
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.inputs = self.base/'单穿'
        self.path = self.inputs/'episode/job/trace.npz'
        self.path.parent.mkdir(parents=True)
        self.doc = dict(layout='demo', start=None, fault=None)
        scene = dict(size=[10.,8.], boxes=[])
        self.spec = dict(jobs=[['b','demo','k']], cases=dict(b=dict(cfg=dict(
            maps=dict(demo=scene), conditions=dict(k=dict(demo={}))))))
        q = np.array([2.,2.,1.,1.,0.,0.,0.])
        self.pairs = np.array([[7,-5*MS,0,10*MS,80*MS,0],[8,60*MS,65*MS,70*MS,150*MS,0]])
        room = audit.Room(scene)
        self.rgb = np.stack([mean2(room,q,i%2) for i in range(4)])
        self.clock, self.exposure = [], []
        for i, image in enumerate(self.rgb):
            j, cam = divmod(i,2)
            frame = Image.fromarray(image)
            vote = audit.driver.sight.interpret(frame)
            self.clock.append([80*j, cam, vote, audit.driver.classify(frame,vote)])
            self.exposure.append([j+7,80*j,cam,self.pairs[j,1+cam],*self.clock[-1][2:],*q])
        self.clock, self.exposure = np.array(self.clock),np.array(self.exposure)
        self.log = np.zeros((16,6),float)
        self.cap = np.zeros((8,7),np.int64)
        self.cap[:,6] = 1
        for j,row in enumerate(self.pairs):
            self.cap[j+6] = [j+6,j*80,row[1],row[4],*self.clock[2*j:2*j+2,3],1]
            for cam in (0,1):
                k=2*j+cam
                self.log[12+k]=[j+6,cam,row[1+cam]/MS,row[4]/MS,self.clock[k,3],1]
        self.obs=np.zeros((41,8))
        ticks=np.arange(11)*20
        idx=5+np.searchsorted(self.pairs[:,4],ticks*MS,side='right')
        self.obs[30:,:3]=np.c_[ticks,idx,(ticks*MS-np.array([-104*MS-2188,-5*MS,60*MS])[idx-5])/MS]
        view=np.zeros((10,20))
        view[:,13:15]=self.cap[idx[:-1],4:6]
        view[:,15:17]=self.obs[30:-1,1:3]
        np.savez(self.path,observations=view,pairs=self.log,warm=np.tile(q,(2,1)),plant=np.tile(q,(10,1)))

    def check(self):
        np.savez(self.inputs/'camera.npz',pairs=self.pairs,exposure=self.exposure)
        np.savez(self.path.parent.parent/'async.npz',capture=self.cap,updates=self.obs)
        np.savez(self.inputs/'demo-rgb.npz',clock=self.clock,rgb=self.rgb)
        with patch.object(audit,'sequence',lambda _:self.pairs), patch.object(audit.Room,'frame',reference2):
            return audit.camera(self.base,self.path,'normal',self.doc,self.spec)[0]

    def test_four_images(self):
        self.assertEqual(self.check()['pixels'],4)

    def test_corrupt_rear_pixel(self):
        self.rgb[-1,11,13,0]^=1
        with self.assertRaisesRegex(ValueError,'pixel demo'):
            self.check()

    def test_relabel_primary_vote(self):
        self.clock[-1,2]+=1
        self.exposure[-1,4]+=1
        with self.assertRaisesRegex(ValueError,'recognition'):
            self.check()

    def test_pose_discontinuity(self):
        self.exposure[2,6]+=.01
        with self.assertRaisesRegex(ValueError,'pose mismatch'):
            self.check()

    def test_missed_update(self):
        self.obs[-1,1]-=1
        with self.assertRaisesRegex(ValueError,'timing'):
            self.check()
