"""Use system PyYAML fallback and redirect the old runner's temporary build into this task."""
import sys
from pathlib import Path
import unittest
work=Path(__file__).resolve().parent
source=Path('unit_tests/task_p30w_sim_real/policy').resolve()
sys.path.append('/usr/lib/python3/dist-packages')
sys.path.insert(0,str(source))
import cutoff_audit
cutoff_audit.HERE=work/'temp'
suite=unittest.defaultTestLoader.discover(str(source))
raise SystemExit(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
