import unittest
from s2r_async.ground_startup import is_startup_error

class Startup(unittest.TestCase):
    def test_only_original_exception(self):
        self.assertTrue(is_startup_error(KeyError('model'),0,160))
        self.assertFalse(is_startup_error(KeyError('other'),0,160))
        self.assertFalse(is_startup_error(KeyError('model'),200,170))
