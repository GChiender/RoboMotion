import unittest
from unittest.mock import patch
import numpy as np
from s2r_driveclock import admit as a


def fixture(delta=0):
    t=np.arange(5501,dtype='i8')*2_000_000
    t[4000:]+=delta
    q=np.zeros((len(t),16,7))
    q[1100:4300,:,3]=500
    q[1500:4000,:,0]=[0,.8,-1.5,0]*4
    q[4000:4300,:,0]=[0,3.1,-2.5,0]*4
    q[:,:,6]=np.arange(len(t))[:,None]%200
    state=np.zeros((len(t),16,8))
    state[:,:,5]=4096
    imu=np.zeros((len(t),10))
    imu[:,9]=1
    imu[:,0]=np.arange(len(t))%2
    data=dict(target=q,state=state,imu=imu)
    for k in list(data):
        data[k+'_board_ns']=t.copy()
        data[k+'_host_mono_ns']=t.copy()
    return data


class TestAdmission(unittest.TestCase):
    def test_threshold(self):
        self.assertEqual([r['eligible'] for r in a.evaluate(fixture())],[1])
        self.assertEqual(a.evaluate(fixture(-1))[0]['eligible'],0)

    def test_broken(self):
        for k in ('target','imu','state'):
            d=fixture()
            d[k+'_host_mono_ns'][2800:]+=22_000_000
            self.assertEqual(a.evaluate(d)[0]['eligible'],0)

    def test_incomplete(self):
        d=fixture()
        d['target'][4300:,:,3]=500
        self.assertEqual(a.evaluate(d)[0]['eligible'],0)

    def test_no_open(self):
        with patch.object(a,'inspect_capture') as read:
            with self.assertRaises(ValueError):
                a.unseal({},'b','wrong','model','criteria')
            read.assert_not_called()

    def test_clock_gap_location(self):
        d=fixture()
        d['state_host_mono_ns'][2111:]+=23_000_000
        g=a.evaluate(d)[0]['gaps']
        self.assertEqual(len(g),1)
        self.assertEqual(g[0]['stream'],'state')
        self.assertEqual(g[0]['before'],4220_000_000)
        self.assertEqual(g[0]['after'],4222_000_000)
        self.assertEqual(g[0]['host_ns'],25_000_000)

    def test_protection(self):
        from pathlib import Path
        import tempfile
        import hashlib
        with tempfile.TemporaryDirectory() as folder:
            model=Path(folder)/'model'
            model.write_bytes(b'MODEL')
            criteria=Path(folder)/'criteria'
            criteria.write_bytes(b'CRITERIA')
            first=dict(eligible=4,history=False,seal='c'*64)
            with self.assertRaises(ValueError):
                a.freeze(first,'b'*64,model,criteria)
            first['eligible']=5
            with self.assertRaises(ValueError):
                a.freeze(first,first['seal'],model,criteria)
            frozen=a.freeze(first,'b'*64,model,criteria)
            fp=hashlib.sha256(frozen).hexdigest()
            with patch.object(a,'inspect_capture') as read:
                with self.assertRaises(ValueError):
                    a.unseal(frozen,'b',fp[:-1],model,criteria)
                criteria.write_bytes(b'ALTERED')
                with self.assertRaises(ValueError):
                    a.unseal(frozen,'b',fp,model,criteria)
                read.assert_not_called()

    def test_history_forbidden(self):
        with patch.object(a,'read_chunk') as read:
            with self.assertRaisesRegex(ValueError,'development session'):
                a.inspect_capture(a.HISTORY)
            read.assert_not_called()

    def test_reuse(self):
        prior=dict(capture_id='a'*32,seal='c'*64,chunks={'0':'d'*64})
        with patch.object(a,'read_chunk') as read:
            for ident,digest,chunk in (('a','b','e'),('b','b','d'),('b','c','e')):
                with patch.object(a,'seal',return_value=(ident*32,digest*64,{'0':chunk*64})):
                    with self.assertRaises(ValueError):
                        a.inspect_capture('b',expected_seal='b'*64,prior=prior)
            read.assert_not_called()

    @staticmethod
    def five(offset):
        x=fixture()
        seq={}
        for k,m in x.items():
            if k.endswith('_ns'):
                seq[k]=np.concatenate([m+offset+i*11_002_000_000 for i in range(5)])
            else:
                seq[k]=np.concatenate([m]*5)
        step=5501
        return [{k:v[i:i+step] for k,v in seq.items()} for i in range(0,5*step,step)]

    def test_five_plus_five(self):
        import hashlib
        def batch(letter,start,first=None):
            chunks={str(i):letter*62+str(i).zfill(2) for i in range(5)}
            with patch.object(a,'seal',return_value=(letter*32,letter*64,chunks)), \
                 patch.object(a,'read_chunk',side_effect=self.five(start)):
                if not first:
                    return a.inspect_capture(letter)
                frozen=a.freeze(first,letter*64,a.s.URDF,a.s.URDF)
                return a.unseal(frozen,letter,hashlib.sha256(frozen).hexdigest(),a.s.URDF,a.s.URDF)
        first=batch('a',a.MIN_NEW_NS)
        with self.assertRaisesRegex(ValueError,'overlap'):
            batch('b',a.MIN_NEW_NS,first)
        second=batch('b',a.MIN_NEW_NS+100_000_000_000,first)
        for one in (first,second):
            self.assertEqual(one['eligible'],5)
            self.assertFalse(one['accepted'])
            self.assertEqual(one['external_pose'],'UNVERIFIED')

    def test_feedback_shape_and_status(self):
        d=fixture()
        d['state'][2100,15,6]=8
        self.assertEqual(a.evaluate(d)[0]['eligible'],0)
        d=fixture()
        d['imu'][2200:2400]=d['imu'][2199]
        self.assertEqual(a.evaluate(d)[0]['eligible'],0)

    def test_split_across_many_small_chunks(self):
        chunks=self.five(a.MIN_NEW_NS)
        split=[{k:val[i:i+1000] for k,val in chunk.items()} for chunk in chunks
               for i in range(0,len(chunk['target']),1000)]
        hashes={str(i):str(i) for i in range(len(split))}
        with patch.object(a,'seal',return_value=('a'*32,'b'*64,hashes)), \
             patch.object(a,'read_chunk',side_effect=split):
            self.assertEqual(a.inspect_capture('a')['eligible'],5)
