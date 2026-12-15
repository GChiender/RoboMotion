from pathlib import Path
import json
from s2r_watch.missions import write
HERE=Path(__file__).resolve().parents[3]/'unit_tests/task_p30w_s2r_response/main'
def load(path):return json.loads(path.read_text())
