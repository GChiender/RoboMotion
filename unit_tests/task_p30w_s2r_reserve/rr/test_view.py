import json,unittest
from pathlib import Path
from s2r_reserve import rr_view

class Page(unittest.TestCase):
    def test_series(self):
        data=rr_view.render(Path(__file__).parent/'正式')
        self.assertIn('轮地',data)
        self.assertNotIn('https://',data)
        d=json.loads(data.split('<script id="data" type="application/json">')[1].split('</script>')[0])
        self.assertEqual(set(d),{'D2L','D2R','CL3','CR2'})
        for item in d.values():
            self.assertEqual(len(item['s']),19)
            self.assertEqual(len(item['s'][15][0]),100)
            self.assertEqual(len(item['s'][18][0]),40)
            self.assertEqual(len(item['N'][0][0]),400)
        self.assertAlmostEqual(d['D2L']['s'][15][0][15],.85495,places=4)
