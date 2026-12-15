import unittest
from p30w_console.sim import valid, catalog


class Cases(unittest.TestCase):
    def test_layout(self):
        data = catalog()
        self.assertEqual(len(data.get("sites", [])), 34)
        self.assertEqual(len(data["cases"]), 8)
        for s in data["sites"]:
            self.assertEqual(len(s["points"]), 3)
            self.assertEqual(sorted(s["order"]), [1, 2, 3])
            for case in data["cases"]:
                self.assertTrue(valid(s["site"], case, "auto"))

    def test_valid(self):
        self.assertTrue(valid("P75", "clear", "manual"))

    def test_fake(self):
        self.assertFalse(valid("P75", "low", "manual"))

    def test_scope(self):
        self.assertFalse(valid("P75", "clear", "hardware"))

    def test_whitelist(self):
        self.assertFalse(valid("../../", "clear", "auto"))

    def test_bad(self):
        self.assertFalse(valid("P75", "custom", "auto"))

    def test_assets(self):
        self.assertEqual(len(catalog().get("meshes", {})), 17)
