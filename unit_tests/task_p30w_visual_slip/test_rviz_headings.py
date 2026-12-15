import json
import math
from pathlib import Path
import subprocess
import unittest

ROOT=Path(__file__).resolve().parents[2]
ROS_PYTHON = ['bash','-c',
              'source /opt/ros/humble/setup.bash && exec /usr/bin/python3 -c "$1"',
              'check-rviz-heading',
              "import json,sys; from slip_rviz import add_headings; "
              "rows=json.load(sys.stdin); add_headings(rows); json.dump(rows,sys.stdout)"]


def headings(rows):
    # RViz and the simulator intentionally use different native Python/ROS ABIs.
    proc=subprocess.run(ROS_PYTHON,input=json.dumps(rows),text=True,capture_output=True,
                        cwd=ROOT/'Tools/p30_route_sim',check=True)
    return json.loads(proc.stdout)


class RenderedAngles(unittest.TestCase):
    def test_lateral_drift_changes_travel_only_and_stopped_course_is_undefined(self):
        rows = headings([{'t':0.,'x':0.,'y':0.,'yaw':0.},
                         {'t':1.,'x':1.,'y':.1,'yaw':0.},
                         {'t':2.,'x':1.,'y':.1,'yaw':.2}])
        self.assertIsNone(rows[0]['course'])
        self.assertAlmostEqual(rows[1]['course'],math.atan2(.1,1.))
        self.assertEqual(rows[2]['optical'],.2)
        self.assertIsNone(rows[2]['course'])

    def test_small_motion_below_threshold_hides_course(self):
        rows = headings([{'t':0.,'x':0.,'y':0.,'yaw':-.5},
                         {'t':1.,'x':0.,'y':.004,'yaw':-.5}])
        self.assertIsNone(rows[-1]['course'])
        self.assertEqual(rows[-1]['optical'],rows[-1]['yaw'])
