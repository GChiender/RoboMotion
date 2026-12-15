import unittest

import numpy as np

from s2r_lighting import view


def room():
    image = np.full((54, 96, 3), 110, dtype=np.uint8)
    image[27:] = 165
    return image


class TestEdges(unittest.TestCase):
    def test_texture_outside_six_rows(self):
        raw = room()
        raw[:, :12] = 125
        raw[25:29, :12] = 175
        result = view.probe(raw)
        self.assertEqual(result['counts'], [12,0])
        self.assertEqual(result['full'], [0,0])
        self.assertEqual(result['code'], 2)

    def test_boundary_counts(self):
        x=room()
        x[27:,:9] = 128
        self.assertEqual(view.probe(x)['code'], 0)
        x[27:,9]=128
        self.assertEqual(view.probe(x)['code'], 2)
        x[39,9,1]=129
        self.assertEqual(view.probe(x)['code'], 0)

    def test_any_colour_band_matters(self):
        x=room()
        x[:,84:] = 100
        x[6,84:87,2] = 119
        result=view.probe(x)
        self.assertEqual(result['counts'], [0,9])
        self.assertEqual(result['diffs'][1][0], [19,0,0])
        self.assertEqual(result['code'], 0)

    def test_darkness_precedence(self):
        x=room()
        x[:,:12]=0
        self.assertEqual(view.probe(x)['cause'], '侧边暗列')
        x[:]=20
        self.assertEqual(view.probe(x)['cause'], '整幅偏暗')

    def test_red_priority(self):
        x=room()
        x[:,84:] = 0
        x[3:6,20:23]=[215,49,31]
        self.assertEqual(view.probe(x)['code'], 1)
        x[3,20,1]=110
        self.assertEqual(view.probe(x)['code'], 2)

    def test_invalid_shape(self):
        for frame in (room().astype(float),room()[1:]):
            with self.assertRaisesRegex(ValueError, 'RGB'):
                view.probe(frame)

    def test_opposite_edge(self):
        x=room()
        x[:,84:]=100
        self.assertEqual(view.probe(x)['counts'], [0,12])

    def test_bright_pixels_count(self):
        x=room()
        x[:36]=0
        self.assertEqual(view.probe(x)['code'],0)
        x[36,62]=0
        self.assertEqual(view.probe(x)['cause'],'整幅偏暗')


class TestScopes(unittest.TestCase):
    def test_complete_can_fail(self):
        self.assertEqual(view.verdict(dict(complete=1,qualified=0)), '完成未过')

    def test_unfinished_pass_is_inconsistent(self):
        with self.assertRaisesRegex(ValueError,'verdict'):
            view.verdict(dict(complete=0,qualified=1))

    def test_labels(self):
        self.assertEqual(view.verdict(dict(complete=0,qualified=0)), '未完成')
        self.assertEqual(view.verdict(dict(complete=1,qualified=1)), '筛查通过')


def png(x):
    from PIL import Image
    import io, base64
    stream=io.BytesIO()
    Image.fromarray(x).save(stream, format='PNG')
    return base64.b64encode(stream.getvalue()).decode()


class TestEvidence(unittest.TestCase):
    def setUp(self):
        a=room()
        a[:,84:]=125
        c=room()
        c[:,84:]=12
        self.row=dict(id='x',site='W101',group='单穿',cam=1,slot_ms=100,stamp_ms=96,link='start',
                      old=png(a),lit=png(room()),cover=png(c),old_vote=2,lit_vote=0,cover_vote=2)
        old=dict(complete=1,qualified=0,reason='complete',restarts=2,unknown=1,frames=57,
                 end_ms=5600,panels=3,extra=1,wait_ms=3300,terminal=0)
        lit=dict(old,restarts=1,unknown=0,qualified=1,extra=0,wait_ms=0)
        self.task=dict(old=old,lit=lit,group='单穿',site='W101')
        self.board=dict(samples=[self.row], runs=[self.task])

    def test_precise_pixel_delta(self):
        db=view.prepare(self.board)
        sample=db['samples'][0]
        self.assertEqual(sample['lit']['changed'],54*12)
        self.assertEqual(sample['cover']['changed'],54*12)
        self.assertEqual(sample['cover']['cause'],'侧边暗列')
        self.assertEqual(sample['old']['cause'],'六行平坦')
        self.assertEqual(sample['lit']['cause'],'未触发')
        self.assertEqual(len(db['images']),3)

    def test_exposure_offset(self):
        self.row.update(stamp_ms=100)
        with self.assertRaisesRegex(ValueError,'exposure'):
            view.prepare(self.board)

    def test_missing_picture(self):
        self.row.update(old='fg==')
        with self.assertRaisesRegex(ValueError,'PNG'):
            view.prepare(self.board)

    def test_edited_vote(self):
        self.row.update(lit_vote=2)
        with self.assertRaisesRegex(ValueError,'vote mismatch'):
            view.prepare(self.board)

    def test_team_repeats_same_observation(self):
        self.board['samples'].append(dict(self.row,id='y'))
        with self.assertRaisesRegex(ValueError,'duplicate sample'):
            view.prepare(self.board)

    def test_duplicate_tasks(self):
        self.board['runs'].append(self.task)
        with self.assertRaisesRegex(ValueError,'duplicate task'):
            view.prepare(self.board)

    def test_missing_trigger(self):
        self.task['old'].update(unknown=2)
        with self.assertRaisesRegex(ValueError,'coverage'):
            view.prepare(self.board)

    def test_missing_frame_pair(self):
        self.task['lit'].update(frames=56)
        with self.assertRaisesRegex(ValueError,'frame count'):
            view.prepare(self.board)

    def test_excess_stops(self):
        self.task['old'].update(extra=3)
        with self.assertRaisesRegex(ValueError,'stops'):
            view.prepare(self.board)

    def test_missing_terminal_wait_not_counted(self):
        self.task['old'].update(complete=0,reason='action_timeout',extra=0,wait_ms=0,terminal=1)
        self.row.update(link='terminal_start')
        actual=view.prepare(self.board)['tasks']['W101']['单穿']['old']
        self.assertEqual((actual['extra'],actual['terminal']), (0,1))

    def test_inconsistent_code(self):
        self.task['old'].update(complete=0)
        with self.assertRaisesRegex(ValueError,'reason'):
            view.prepare(self.board)

    def test_html_in_label(self):
        self.assertNotIn('<',view.embed({'id':'</script><img>'}))

    def test_static_rerender(self):
        import json
        from hashlib import sha256
        from pathlib import Path
        from tempfile import TemporaryDirectory
        with TemporaryDirectory(dir=Path(__file__).parent) as folder:
            source=Path(folder)/'看板.json'
            source.write_text(json.dumps(self.board),encoding='utf8')
            page=view.render(folder)
            self.assertEqual(page,view.render(folder))
            self.assertIn(sha256(source.read_bytes()).hexdigest(),page)
            self.assertNotIn('__DATA__',page)

    def test_submillisecond_mixup(self):
        self.row['slot_ms']=100.1
        with self.assertRaisesRegex(ValueError,'exposure'):
            view.prepare(self.board)

    def test_cover_cannot_move_another_pixel(self):
        c=room()
        c[:,84:]=12
        c[13,10]=1
        self.row.update(cover=png(c))
        with self.assertRaisesRegex(ValueError,'cover pixels'):
            view.prepare(self.board)

    def test_linked_count(self):
        self.row.update(link='during')
        with self.assertRaisesRegex(ValueError,'stop link'):
            view.prepare(self.board)

    def test_sample_not_on_old_trajectory(self):
        self.row.update(slot_ms=6000,stamp_ms=5996)
        with self.assertRaisesRegex(ValueError,'after end'):
            view.prepare(self.board)
