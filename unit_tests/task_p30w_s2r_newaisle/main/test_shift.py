from pathlib import Path
import fcntl,json,os,tempfile,unittest
from unittest.mock import patch
from s2r_newaisle import shift

class Shift(unittest.TestCase):
    def setUp(self):
        tmp=tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.loc=Path(tmp.name)/'shift'
        self.calls=[]
        self.order=['V701','V703','V702']
        self.source=shift.reference()
        def simulate(method,sites):
            self.calls.extend(sites)
            return self.source[method][sites[0]]
        stub=patch.object(shift.agent,'run',side_effect=simulate)
        self.stub=stub.start()
        self.addCleanup(stub.stop)

    def start(self,order=None,**kw):
        return shift.execute(self.loc,'start',sites=order or self.order,**kw)

    def resume(self,**kw):
        return shift.execute(self.loc,'resume',**kw)

    def test_boundary(self):
        self.assertEqual(self.start(count=1)['state'],'PAUSED')
        self.assertEqual(shift.execute(self.loc,'status')['pending'],self.order[1:])
        self.assertEqual(self.calls,['V701'])
        self.assertEqual(self.resume()['state'],'COMPLETED')
        self.assertEqual(self.resume()['completed'],self.order)
        self.assertEqual(self.calls,self.order)

    def test_last_review(self):
        self.start(['V701','V721'])
        r=self.resume()
        self.assertEqual((r['state'],r['blocked'],r['pending']),('REVIEW','V721',[]))
        self.assertEqual(self.calls,['V701','V721'])

    def test_no_skipping(self):
        r=self.start(['V701','V721','V702'])
        self.assertEqual(r['completed'],['V701'])
        self.assertEqual(self.resume()['pending'],['V702'])
        self.assertEqual(self.calls,['V701','V721'])

    def test_crash(self):
        self.start(count=1)
        self.stub.side_effect=KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):self.resume()
        self.stub.reset_mock()
        self.assertEqual(self.resume()['blocked'],'V703')
        self.stub.assert_not_called()

    def test_missing(self):
        self.start(count=1)
        self.stub.side_effect=OSError('missing receipts')
        self.assertEqual(self.resume()['state'],'REVIEW')
        self.assertEqual(self.resume()['blocked'],'V703')
        self.assertEqual(self.stub.call_count,2)

    def test_fake_success(self):
        self.stub.side_effect=lambda m,s:self.source[m]['V701']
        r=self.start()
        self.assertEqual((r['blocked'],r['pending']),('V703',['V702']))
        self.assertEqual(self.resume()['state'],'REVIEW')
        self.assertEqual(self.stub.call_count,2)

    def test_lock(self):
        self.start(count=1)
        fd=os.open(self.loc,os.O_DIRECTORY)
        try:
            fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
            with self.assertRaises(BlockingIOError):self.resume()
        finally:os.close(fd)
        self.assertEqual(self.calls,['V701'])

    def test_start_twice(self):
        self.start(count=1)
        with self.assertRaises(FileExistsError):self.start()
        self.assertEqual(self.calls,['V701'])

    def test_edited(self):
        self.start(count=1)
        f=self.loc/'001-end.json'
        d=json.loads(f.read_bytes())
        d['report']['results'][0]['trace'].reverse()
        f.write_text(json.dumps(d))
        with self.assertRaises(ValueError):self.resume()
        self.assertEqual(self.calls,['V701'])

    def test_ledger_gap(self):
        self.start(count=2)
        (self.loc/'001-end.json').rename(self.loc/'004-end.json')
        with self.assertRaises(ValueError):self.resume()

    def test_mode(self):
        self.start(fresh=True,count=1)
        self.assertEqual(self.resume()['method'],'dispatch')
        self.assertTrue(all(a.args[0]=='dispatch' for a in self.stub.call_args_list))

    def test_inputs(self):
        for order in [['V701','V701'],['V704','K612']]:
            with self.assertRaises(ValueError):self.start(order)
        with self.assertRaises(ValueError):self.start(count=0)
        self.assertFalse(self.loc.exists())
