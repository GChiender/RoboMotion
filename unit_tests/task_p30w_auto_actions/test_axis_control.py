import contextlib
import io
import json
import sys
import unittest
from unittest.mock import patch
import test_runner
from test_drive import Clock, Controller, ZERO
sys.path.insert(0, str(test_runner.APP.parent))
import auto_action_drive as drive

EXPECTED = {'纯左横移':(0.,.60,0.), '纯右横移':(0.,-.60,0.),
            '纯前进':(.24,0.,0.), '纯后退':(-.34,0.,0.)}


for prefix,x,b,y in [('下探',.21,.30,.52),('慢速',.23,.33,.57),('对照',.28,.40,.70)]:
    EXPECTED.update({prefix+'左横移':(0.,y,0.),prefix+'右横移':(0.,-y,0.),
                     prefix+'前进':(x,0.,0.),prefix+'后退':(-b,0.,0.)})


class Receiver(Controller):
    def __init__(self,clock,interfere=None):
        super().__init__(clock)
        self.interfere=interfere

    def turn_arbiter_samples(self):
        t=self.clock.t
        frames=[(t-i*1_000_000,*self.target) for i in (81,61,41,21,1)]
        if self.interfere is not None:
            self.interfere(self,frames)
        return frames,frames[-1] if frames else None


class Axis(unittest.TestCase):
    def test_preview(self):
        app=test_runner.load()
        for name,target in EXPECTED.items():
            with self.subTest(name=name):
                self.assertIn(name,app.ACTIONS)
                self.assertEqual(app.action_parameters(name),dict(
                    target=dict(zip(('x','y','yaw'),target)),
                    schedule=dict(pre_s=2,post_s=2,move_s=1.2,rate_hz=10)))
        with patch.object(app.CLIPS,'active_session',side_effect=AssertionError('live session')), \
                contextlib.redirect_stdout(io.StringIO()) as data:
            self.assertEqual(app.main(['--axis-plan']),0)
        plan=json.loads(data.getvalue())
        self.assertEqual(set(plan),set(EXPECTED) | {'短时左横移','下探左横移2秒'})
        for name in plan:
            self.assertEqual(app.action_parameters(name),plan[name])

    def run_one(self,name,alter=None):
        self.clock=Clock()
        self.ctrl=Receiver(self.clock,alter)
        self.events=[]
        return drive.execute(name,self.ctrl,lambda:None,self.events.append,clock=self.clock)

    def test_exact_sequence(self):
        self.assertTrue(set(EXPECTED)<=set(drive.ACTIONS))
        for name,v in EXPECTED.items():
            result=self.run_one(name)
            self.assertEqual([u for _,u in self.ctrl.calls],[ZERO]*20+[v]*12+[ZERO]*20)
            self.assertEqual([t-self.ctrl.calls[0][0] for t,_ in self.ctrl.calls],
                             [100_000_000*k for k in range(52)])
            self.assertEqual(result['send_count'],52)
            self.assertFalse(result['physical_stop_verified'])
            self.assertTrue(result['arbiter_zero_observed'])
            self.assertGreaterEqual(sum(x['event']=='arbiter_sample' for x in self.events),260)

    def test_hidden_axis_conflict_aborts(self):
        for tick in (10,22,36,52):
            for value in ((.11,.6,0.),(0.,.6,-.01)):
                def inject(ctrl,rows):
                    if len(ctrl.calls)==tick:
                        rows[2]=(rows[2][0],*value)
                with self.subTest(tick=tick,value=value), self.assertRaisesRegex(RuntimeError,'串轴'):
                    self.run_one('纯左横移',inject)
                self.assertEqual(len(self.ctrl.calls),tick+6)
                self.assertEqual([u for _,u in self.ctrl.calls[-6:]],[ZERO]*6)
                self.assertTrue(any(r['event']=='axis_conflict' for r in self.events))

    def test_missing_reversed_late_or_restarted_echo_aborts(self):
        for why in ('wrong_sign','late','order','gap','restarted','missing'):
            def inject(ctrl,rows):
                k=len(ctrl.calls)
                if why=='wrong_sign' and k==22:
                    rows[2]=(rows[2][0],0.,-.6,0.)
                if why=='order' and k==22:
                    rows[2],rows[3]=rows[3],rows[2]
                if why=='late' and 20<k<=24:
                    rows[:]=[(r[0],*ZERO) for r in rows]
                if why=='gap' and k==22:
                    rows[:]=[(rows[-1][0]+2_000_000,*ctrl.target)]
                if why=='restarted' and k==37:
                    rows[0]=(rows[0][0],0.,.6,0.)
                if why=='missing' and k==22:
                    rows.clear()
            with self.subTest(why=why), self.assertRaises(RuntimeError):
                self.run_one('纯左横移',inject)
            self.assertEqual([u for _,u in self.ctrl.calls[-6:]],[ZERO]*6)

    def test_site_before_lease(self):
        app=test_runner.load()
        for tty,answers in ((False,[]),(True,['1']), (True,['nan']), (True,['inf']),
                            (True,['2.1','纯右横移']), (True,['不清楚'])):
            with self.subTest(tty=tty,answers=answers), patch.object(sys.stdin,'isatty',return_value=tty), \
                    patch('builtins.input',side_effect=answers), self.assertRaises(ValueError):
                app.confirm_axis_site('纯左横移')
        with patch.object(sys.stdin,'isatty',return_value=True), \
                patch('builtins.input',side_effect=['2.5','纯左横移']):
            self.assertEqual(app.confirm_axis_site('纯左横移'),2.5)

    def test_cli_owner_restored_after_abort(self):
        import test_velocity_owner_cli
        f=test_velocity_owner_cli.OwnerCLI()
        f.setUp()
        self.addCleanup(f.doCleanups)
        cmd=['--borrow-gamepad','--run','纯左横移']
        def motion(action,ctrl,health,journal):
            health()
            raise KeyboardInterrupt()
        with patch.object(f.app,'confirm_axis_site',side_effect=ValueError('净空')), self.assertRaisesRegex(ValueError,'净空'):
            f.app.main(cmd)
        self.assertFalse(f.events)
        with patch.object(f.app,'confirm_axis_site',return_value=3.), \
                patch.object(f.app,'execute_motion',side_effect=motion),self.assertRaises(KeyboardInterrupt):
            f.app.main(cmd)
        self.assertEqual(f.events,['borrow','guard','restore'])
        self.assertEqual(f.borrow_options,dict(allow_release=True,require_locomotion=True))
        f.events.clear()
        with patch.object(f.app,'confirm_axis_site',return_value=3.), \
                patch.object(f.app,'execute_motion',side_effect=motion),self.assertRaises(KeyboardInterrupt):
            f.app.main(cmd[1:])
        self.assertEqual(f.borrow_options,dict(allow_release=False,require_locomotion=True))
        self.assertIn('guard',f.events)
