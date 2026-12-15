from unittest.mock import patch
from samples import Sample, digest
from s2r_impact import archive_local as arc


class SourceRace(Sample):
    def test_a07_mutation_does_not_poison_store(self):
        target = digest(self.a) + '.txt'
        pos = self.backup / '.仿真对象' / target
        original = self.a.read_bytes()
        publish = arc.b.publish_file

        def mutate_then_copy(path, write):
            if path.name == target:
                self.a.write_text('simulated concurrent change')
            return publish(path, write)

        with patch.object(arc.b, 'publish_file', mutate_then_copy), self.assertRaises(ValueError):
            arc.freeze(self.backup, self.expected)
        self.assertFalse(pos.exists())
        self.assertEqual(list((self.backup / '仿真增量').iterdir()), [])
        self.a.write_bytes(original)
        arc.freeze(self.backup, self.expected)
        self.assertEqual(pos.read_bytes(), original)
