from unittest import TestCase
from s2r_endtour import queue
class Queue(TestCase):
    def test_two_budgets(self):
        self.assertEqual(queue.choose(1200000)['site'],'V708')
        self.assertIsNone(queue.choose(900000))
        self.assertIsNone(queue.choose(1200000,'V707'))
        self.assertIsNone(queue.choose(1200000,'V726'))
    def test_scope(self):
        for v in (None,True,1200,900000.0,1200001):
            with self.assertRaises(ValueError):queue.plan(v)
    def test_total(self):
        rows=queue.plan(1200000)
        self.assertEqual(len(rows),32)
        self.assertEqual(sum(r['eligible'] for r in rows),13)
        self.assertEqual(len(set(r['route'] for r in rows)),32)
