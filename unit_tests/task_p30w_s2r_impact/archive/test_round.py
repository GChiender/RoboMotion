from unittest.mock import patch
from samples import Sample, digest
from s2r_impact import archive_local as arc


class RoundTrip(Sample):
    @patch('socket.socket.connect', side_effect=AssertionError('unexpected connection'))
    def test_a01_readback_and_reuse(self, connect):
        note = arc.freeze(self.backup, self.expected)
        self.assertEqual(note.get('new_paths'), 3)
        self.assertEqual(note['unique_objects'], 2)
        self.assertIs(note['remote_uploaded'], False)
        self.assertEqual(digest(self.sums), self.expected)
        before = {p: (p.stat().st_ino, digest(p)) for p in self.backup.rglob('*') if p.is_file()}
        self.assertEqual(len(before), 5)
        self.assertEqual(note, arc.freeze(self.backup, self.expected))
        self.assertEqual(before, {p: (p.stat().st_ino, digest(p)) for p in self.backup.rglob('*') if p.is_file()})
        connect.assert_not_called()
