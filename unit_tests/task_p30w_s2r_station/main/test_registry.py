import unittest
from s2r_station import registry as r
class LayoutIndex(unittest.TestCase):
 def test_counts(self):
    rows=r.rows()
    self.assertEqual((len(rows),len({x[2] for x in rows})),(500,115))
    self.assertEqual(len([x for x in rows if x[-1]]),32)
    for k in (0,3,4):self.assertEqual(len(set(x[k] for x in rows)),500)
    for item in rows:
        self.assertEqual(bool(item[-1]),item[0] in {'K'+str(i) for i in range(601,633)})
 def test_escape(self):
    self.assertNotIn('</script><script>',r.render([['K601','</script><script>','*','b','c','gpt']]))
