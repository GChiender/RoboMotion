import unittest
from media_review import compare, align, span

class Frames(unittest.TestCase):
    def point(self,i,ns,epoch=1,boot='x'):
        return dict(sequence=i, epoch=epoch, boot_id=boot, board_unix_ns=ns,
                    v4l2_mono_ns=ns, host_rx_mono_ns=ns)
    def test_seq(self):
        p=self.point(5,0)
        self.assertEqual(compare(p,self.point(8,300000000))['missing'],2)
        self.assertEqual(compare(p,self.point(6,1300000000))['missing'],0)
        self.assertEqual(compare(p,self.point(6,1300000000))['long_gap'],1)
        self.assertEqual(compare(self.point((1<<32)-1,0),self.point(0,100000000))['missing'],0)
        self.assertEqual(compare(p,self.point(5,90000000))['duplicate'],1)
        self.assertEqual(compare(p,self.point(3,90000000))['reversed_seq'],1)
    def test_epoch(self):
        x=self.point(81,70000000)
        for e,b in [(2,'x'),(1,'y'),(2,'y')]:
            delta=compare(x,self.point(3000,0,e,b))
            self.assertEqual((delta['split'],delta['missing'],delta['reversed_clock']),(1,0,0))
    def test_dual(self):
        self.assertEqual(align([0,99,200],[1,3,100,215],20),[(0,1),(99,100),(200,215)])
        self.assertEqual(align([10,20],[15],5),[(10,15)])
        self.assertEqual(align([1],[900],20),[])
        self.assertEqual(align([1],[],2),[])
    def test_span(self):
        self.assertEqual(span([(1,2),(10,11),(1000,999),(1001,1000),(1009,1010)],100),9)
        self.assertEqual(span([(1,2)],100),0)
