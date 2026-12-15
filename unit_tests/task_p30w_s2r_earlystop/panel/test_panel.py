import unittest
from PIL import Image
from s2r_earlystop.panel import baseline,classify,make

class Station(unittest.TestCase):
    def test_green_patch_wrong(self):
        image=make('alarm',1234,'decoy',2)
        self.assertEqual(baseline(image),'normal')
        self.assertEqual(classify(image),'unknown')

    def test_corrupt(self):
        for variant in ('partial','damage','cover','conflict'):
            for seed in range(20):
                with self.subTest(variant=variant,seed=seed):
                    self.assertNotEqual(classify(make('normal',seed,variant,3)),'normal')

    def test_no_promotion(self):
        from s2r_earlystop.panel import VARIANTS,STATES
        for variant in VARIANTS:
            for state in STATES:
                for held in (False,True):
                    frame=make(state,19,variant,1,held)
                    before=frame.tobytes()
                    r=baseline(frame)
                    self.assertIn(classify(frame),[r,'unknown'] if r=='normal' else [r])
                    self.assertEqual(before,frame.tobytes())

    def test_keep_clean(self):
        from patrol30.mission import panel
        for seed in range(20):
            for state in ('normal','alarm'):
                self.assertEqual(panel(state,seed).tobytes(),make(state,seed).tobytes())
                for held in (False,True):
                    self.assertEqual(classify(make(state,seed,'clean',2,held)),state)

from io import BytesIO
from s2r_earlystop.panel_audit import classify_png,decode

class FormatTest(unittest.TestCase):
    def setUp(self):
        b=BytesIO();make('normal',2345).save(b,format='PNG');self.png=b.getvalue()

    def test_drop_and_corrupt(self):
        self.assertEqual(classify_png(self.png),'normal')
        for data in (b'',self.png[:-2],self.png[:64],self.png+b'wrong',
                     self.png[:50]+bytes([self.png[50]^1])+self.png[51:]):
            with self.subTest(length=len(data)):
                self.assertEqual(classify_png(data),'unknown')

    def test_no_fixture_metadata(self):
        from PIL.PngImagePlugin import PngInfo
        info=PngInfo();info.add_text('status','alarm')
        output=BytesIO()
        make('normal',2345).save(output,format='PNG',pnginfo=info)
        clean=decode(output.getvalue())
        self.assertEqual(clean.info,{})
        self.assertEqual(classify(clean),'normal')

    def test_invalid_input(self):
        for bad in (Image.new('L',(192,116)),Image.new('RGB',(191,116)),None,False):
            self.assertEqual(classify(bad),'unknown')

    def test_stale_pixels(self):
        a=make('normal',44,'clean',3,True)
        b=make('alarm',44,'stuck',3,True)
        self.assertEqual(a.tobytes(),b.tobytes())
        self.assertEqual(classify(b),'normal')

from tempfile import TemporaryDirectory
from pathlib import Path
from s2r_earlystop.panel_run import three,offsets

class ReviewTest(unittest.TestCase):
    def test_three_visits(self):
        with TemporaryDirectory(dir=Path(__file__).parent) as home:
            for i in range(3):
                for signal,reason in [('alarm','panel_alarm'),('unknown','panel_unreadable')]:
                    labels=['normal']*3
                    labels[i]=signal
                    n,why,_=three(Path(home)/(signal+str(i)),labels)
                    self.assertEqual((n,why),(i,reason))
            n,why,_=three(Path(home)/'normal',['normal']*3)
            self.assertEqual((n,why),(3,'all_signed'))

    def test_unseen_displacement(self):
        for station in (1,2,3):
            for seed in (43415,337,202605):
                x,y=offsets(make('normal',seed,'clean',station,True))
                self.assertTrue(9<=abs(x)<=14 and 6<=abs(y)<=9)

    def test_fixture_not_argument(self):
        import inspect
        self.assertEqual(list(inspect.signature(classify).parameters),['image'])
        self.assertEqual(list(inspect.signature(baseline).parameters),['image'])
