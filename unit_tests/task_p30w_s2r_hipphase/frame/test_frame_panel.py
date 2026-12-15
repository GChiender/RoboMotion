import unittest
from s2r_hipphase.frame_panel import schedule, trial
from s2r_hipphase.frame_delay import M
from s2r_hipphase.frame_chain import Channel,review

def source():
    return [dict(index=i,rear_seq=i+(i>24),front_seq=i+(i>24),rear_deg=1.,front_deg=1.5,
            rear_imu_ns=i*101*M,front_imu_ns=(i*101-1)*M,rear_host_ns=(i*101+98)*M,
            front_host_ns=(i*101+99)*M,available_ns=(i*101+99)*M) for i in range(100)]
def caps():
    return [dict(ms=4000+i,version=0,reading='open') for i in (0,100,200)]
def synthetic(fault):
    events=[dict(ms=4600,job='a',cursor=1,stopped=True,status='ACCEPTED',block=False,ok=False)]
    boards=[dict(start=4000,ms=4600,captures=caps(),decision='go')]
    job=dict(events=events,boards=boards,changes=[])
    return trial(source(),24,job,4600,'stable',fault)[0]
class TestIntegration(unittest.TestCase):
    def test_shift_monotonic(self):
        stream=schedule(source(),24,4000,'measured')
        p=next(p for p in stream if p.stamp==4200)
        self.assertEqual(p.arrival,4200*M)
        self.assertNotIn(4100,[p.stamp for p in stream])
        self.assertEqual((p.rear,p.front),(1.,1.5))
    def test_hidden(self):
        self.assertEqual(synthetic('shown')['grant'],0)
        self.assertEqual(synthetic('hidden')['false_go'],1)
        self.assertEqual(synthetic('report_late')['false_go'],1)
        self.assertEqual(synthetic('hidden')['grant'],1)
        self.assertEqual(synthetic('timing')['false_go'],0)
    def test_faults(self):
        for fault in ['loss','outage','imu','late_image','bias_plus','bias_minus','lag101','link201']:
            self.assertEqual(synthetic(fault)['grant'],0,fault)
    def test_cancel(self):
        seq=schedule(source(),24,4000,'follow_loss')
        c=Channel(1600,seq,[],None)
        result,slot=review('a',4000,caps(),None,None,None,50,50,channel=c)
        self.assertEqual(result['decision'],'go')
        events=[dict(ms=4600+200*i,job='b',cursor=2,stopped=True,
           status='ACCEPTED' if i==12 else 'QUEUED' if i==11 else 'HOLD',block=i==0,ok=1<=i<=11)
           for i in range(13)]
        self.assertEqual(c.follow(slot,events),0)
    def test_gap_overlap(self):
        seq=schedule(source(),24,4000,'frame_loss')
        self.assertEqual([p.stamp for p in seq if 4000<=p.stamp<=5200],[4000,5200])
    def test_frozen(self):
        self.assertEqual(synthetic('watermark')['grant'],0)
    def test_late_follow(self):
        seq=schedule(source(),24,4000,'follow_4200')
        self.assertEqual(seq[-1].stamp,8100)
    def test_late_cost(self):
        job=synthetic('late_image')
        self.assertEqual(job['missing_images'],0)
        self.assertEqual(job['missing_imu'],0)
        self.assertEqual(synthetic('outage')['missing_images'],4)
        self.assertEqual(synthetic('imu')['missing_imu'],4)
