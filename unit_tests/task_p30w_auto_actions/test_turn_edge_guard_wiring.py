"""Check the directed recorder guard through a normal signed turn and its SDK submissions."""
from contextlib import nullcontext
import json
import sys
import types
import unittest
from unittest.mock import patch

import test_runner
from test_drive import Clock, ZERO
from test_turn_control import TurnPlant
import auto_action_turn


class DirectedTurnCapture(unittest.TestCase):
    def test_new_gap_during_send_journaling_prevents_nonzero_and_sends_abort_zeros(self):
        fixture = test_runner.Runner()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        app, session = fixture.mod, fixture.s
        source = session / "定向遥测实录"
        fixture.put("定向遥测实录/session.json", dict(fixture.meta, capture_id="directed",
                    parent_capture_id=fixture.cap, edge_struct="<BQQQQQQ"))
        clock = Clock()
        plant = TurnPlant(clock)
        plant.check_locomotion = lambda: None
        armed = []
        fault = False

        class Guard:
            def __init__(self, path, after_ns):
                armed.append(path)

            def check(self):
                if fault:
                    raise ValueError("new joint interval")

        def execute(action, controller, health, log, **kwargs):
            def journal(row):
                nonlocal fault
                log(row)
                if row["event"] == "send_attempt" and row["phase"] == "move":
                    fault = True
            return auto_action_turn.execute_turn(action, controller, health, journal, clock=clock, **kwargs)

        with patch.object(app, "choose_source", return_value=source), patch.object(app, "health"), \
             patch.dict(sys.modules, {"auto_action_edges": types.SimpleNamespace(DirectedEdgeGuard=Guard)}):
            with self.assertRaisesRegex(ValueError, "new joint interval") as outcome:
                app.run_trial(session, "原地右转5度", lambda *a, **kw: nullcontext(plant), execute)
        self.assertEqual(armed, [source])
        self.assertTrue(all(command == ZERO for _, command in plant.commands))
        trial = outcome.exception.trial_directory
        events = [json.loads(row) for row in (trial / "commands.jsonl").read_text().splitlines()]
        self.assertEqual(sum(row["event"] == "sent" and row["phase"] == "abort" for row in events), 6)
        self.assertEqual(json.loads((trial / "trial.json").read_text())["execution_status"], "aborted")
