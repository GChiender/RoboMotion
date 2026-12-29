import base64
import json
import numpy as np
import unittest
from brake_view import encode, make_page, pick_key, decode


class Chart(unittest.TestCase):
    def test_rounding(self):
        values = np.array([np.linspace(-1.1, 1.7, 120), np.zeros(120)])
        block = encode(values)
        a = decode(block)
        np.testing.assert_allclose(a, values, atol=3e-5, rtol=0)
        for bad in (np.empty((0, 0)), np.array([[np.inf]]), np.array([[np.nan]])):
            with self.assertRaises(ValueError):
                encode(bad)
        with self.assertRaises(ValueError):
            decode([1, 1, "AA=="])

    def test_reference_and_law_keys(self):
        a = ("D02", 0.7, "nominal", 200, "board")
        self.assertEqual(pick_key(a, "zero"), "D02|0.7|nominal|200|board|zero")
        self.assertNotEqual(pick_key(a, "rolling"), pick_key(a, "zero"))

    def test_json_cannot_close_script(self):
        template = "<script>const d=__RECORDS__</script>"
        body = make_page(template, {"name": "</script><script>globalThis.x=0"})
        self.assertEqual(body.count("</script>"), 1)
        with self.assertRaises(ValueError):
            make_page("", {})
