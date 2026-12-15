import json
import unittest
from s2r_continuum import view


def queue_data():
    rows = [dict(site='V702', epoch_ms='0', dispatch_ms='0', absolute_end_ms='400', end_ms='400',
                 visits='3', qualified='1', complete='1', fault_ms='', absolute_fault_ms='', mode='hybrid'),
            dict(site='V703', epoch_ms='600', dispatch_ms='400', absolute_end_ms='950', end_ms='350',
                 visits='3', qualified='1', complete='1', fault_ms='', absolute_fault_ms='', mode='gpt')]
    visits = [dict(site=r['site'], station=str(i), at=str(100*i), ack=str(100*i+10)) for r in rows for i in range(1, 4)]
    status = dict(state='COMPLETED', maps=2, confirmed=6, fault_ms=None, pending=[], unfinished=[])
    return rows, visits, status


class ClockView(unittest.TestCase):
    def test_no_fault_at_normal_end_and_station_times_use_epoch(self):
        ticks = view.queue_ticks(*queue_data())
        self.assertEqual(len(ticks), 2)
        self.assertEqual(ticks[-1]['acks'], [710, 810, 910])
        self.assertIsNone(ticks[-1]['fault'])

    def test_exclude_held_transfer_from_receipts(self):
        rows, visits, status = queue_data()
        rows[-1].update(complete='0', visits='0', fault_ms='0', absolute_fault_ms='600')
        status.update(state='REVIEW', confirmed=3, fault_ms=600, unfinished=[1, 2, 3])
        ticks = view.queue_ticks(rows, visits[:3], status)
        self.assertEqual(len(ticks), 2)
        self.assertEqual(ticks[-1]['fault'], 600)
        self.assertEqual(ticks[-1]['acks'], [])

    def test_epoch_reset(self):
        rows, visits, status = queue_data()
        rows[-1]['dispatch_ms'] = '0'
        with self.assertRaises(ValueError):
            view.queue_ticks(rows, visits, status)

    def test_incomplete_is_not_success(self):
        rows, visits, status = queue_data()
        rows[-1]['qualified'] = '0'
        with self.assertRaises(ValueError):
            view.queue_ticks(rows, visits, status)

    def test_pending_capture_never_acknowledged(self):
        visits = [dict(station='1', at='5', ack='10')]
        self.assertEqual(view.station_log(visits, [5, 30], 35, 100), [[5, 10], [30, None]])

    def test_no_credit_after_abort(self):
        visits = [dict(station='1', at='5', ack='10')]
        with self.assertRaises(ValueError):
            view.station_log(visits, [5], 9, 100)

    def test_inline_safety(self):
        label = '</script>楼梯间'
        self.assertNotIn('<', view.encode(label))
        self.assertEqual(json.loads(view.encode(label)), label)

    def test_review_cannot_hide_remaining_stations(self):
        rows, visits, status = queue_data()
        rows[-1].update(complete='0', visits='1', fault_ms='300', absolute_fault_ms='900')
        status.update(state='REVIEW', confirmed=4, fault_ms=900, unfinished=[])
        with self.assertRaises(ValueError):
            view.queue_ticks(rows, visits[:4], status)

    def test_stop_cannot_claim_completion(self):
        rows, visits, status = queue_data()
        rows[-1].update(fault_ms='310', absolute_fault_ms='910')
        status.update(state='REVIEW', fault_ms=910)
        with self.assertRaises(ValueError):
            view.queue_ticks(rows, visits, status)

    def test_capture_order_must_match_station(self):
        with self.assertRaises(ValueError):
            view.station_log([dict(station='2', at='45', ack='90')], [45], None, 100)

    def test_confirmation_at_fault_is_not_credited(self):
        with self.assertRaises(ValueError):
            view.station_log([dict(station='1', at='5', ack='10')], [5], 10, 80)
