"""Explicit check of frozen old development and generated exercise outputs only."""
from collections import Counter
import csv
import json
import unittest

from run import SOURCE, HERE, digest

ROOT=SOURCE/'新场分组与动力学接入'


def read(p):
    return json.loads(p.read_bytes())


class Outputs(unittest.TestCase):
    def inspect(self,kind):
        folder=ROOT/(kind+'分组复核')
        report=read(folder/'groups.json')
        decoded=ROOT/('合成解码' if kind=='合成' else '旧A全场')
        self.assertEqual(digest(decoded/'source.json'),report['source_sha256'])
        self.assertEqual(digest(decoded/'native.npz'),report['native_sha256'])
        self.assertFalse(any(report[k] for k in ('real_quota','physical_transfer','independent_validation')))
        for path,h in report['scripts'].items():
            self.assertEqual(digest(HERE/path),h)
        for path,h in report['tables_sha256'].items():
            self.assertEqual(digest(folder/path),h)
        return report,folder

    def test_old(self):
        data,folder=self.inspect('旧A')
        self.assertEqual(data['mode'],'historical')
        self.assertEqual((data['eligible'],data['scored']),(0,0))
        self.assertEqual(len(data['groups']),4)
        self.assertEqual([r['anchor_ns'] for r in data['groups'][1:]],read(SOURCE/'输入/A.json')['anchors'])
        self.assertTrue(all('hold_short' in r['issues'] for r in data['groups']))
        self.assertEqual(len(data['gaps']),103)
        self.assertEqual(len(data['events']),36)
        self.assertFalse(data['resets'])

    def test_exercise(self):
        data,folder=self.inspect('合成')
        self.assertEqual(data['mode'],'exercise')
        self.assertEqual((data['eligible'],data['scored']),(5,5))
        self.assertFalse(data['resets'] or data['gaps'])
        rows=data['groups']
        self.assertTrue(all(a['stop_ns']<=b['start_ns'] for a,b in zip(rows,rows[1:])))
        for g in rows:
            self.assertEqual(g['quiet_ns'],5_190_000_000)
            path=folder/g['result']
            self.assertEqual(digest(path),g['result_sha256'])
            result=read(path)
            self.assertEqual(result['marks'],g['marks'])
            self.assertEqual(set(result['models']),{'sr8','ref_j'})
            for name,m in result['models'].items():
                self.assertEqual(digest(path.parent/m['curves']),m['curves_sha256'])
                self.assertEqual(m['fingerprint'],data['model_card']['profiles'][name]['fingerprint'])
                self.assertEqual(len(m['phases']),6)
        for table,n in [('分阶段误差',1440),('逐轴时延',480)]:
            with (folder/(table+'.csv')).open(encoding='utf-8-sig') as f:
                items=list(csv.DictReader(f))
            self.assertEqual(len(items),n)
            self.assertTrue(all(i['类别']=='合成演练' for i in items))
        print(Counter((i['模型'],i['阶段'],i['区间4ms初筛']) for i in items))
        self.assertTrue(all(i['未验证原因'] for i in items if i['区间4ms初筛']=='未验证'))


if __name__=='__main__':
    unittest.main(verbosity=2)
