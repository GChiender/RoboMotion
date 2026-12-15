"""Fixed, short zero-command continuations only. Sensors, policy, hold and contact remain live."""
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from s2r_earlystop import coast
from s2r_frontier.surface import sample
from s2r_arrival import pulse
from .pose_fork import inputs, start, rig, state, require, summarize
from . import pose, pose_inventory


def simulate(src, first, end, treatment):
    w, plant = start(src, first)
    original = w.actor.step
    priming = True
    def target(*a):
        return src['target'][first-1].copy() if priming else original(*a)
    w.actor.step = target
    log = []
    (pose.attach if treatment else coast.attach)(w, 'split', log)
    # The immediately preceding reference selects the actor handoff. Its observations cannot
    # trigger the trim while moving, and nothing from future steps is available to the rule.
    w.actor.step(*w.aged, src['command'][first-1])
    priming = False
    rule = w.actor.step
    keeper = pulse.controller()('ramp')
    keeper.xy.extend(map(tuple, src['obs'][first-5:first, 2:4]))
    goal = src['tasks'][int(src['obs'][first, 1])]
    def command(omega, down, q, v, cmd):
        mixed = rule(omega, down, q, v, cmd)
        keeper.observe(*delivered, goal[1], goal[2])
        return keeper.apply(cmd, q[-4:], v[-4:], mixed)
    w.actor.step = command
    states = [state(w)]
    targets = []
    for k in range(first, end):
        delivered = sample(w)
        action, hit = plant.step(w, np.zeros(3))
        require(not hit and not hasattr(plant, 'issue'), 'wall contact')
        targets.append(action)
        states.append(state(w))
    x, y = np.asarray(states), np.asarray(targets)
    raw, gz, durations = map(np.array, zip(*log))
    z = np.ones(len(raw), dtype=bool)
    z[0] = False
    cmd = src['command'][first-1:end]
    require(np.all(np.max(abs(x[:-1,25:29]), axis=1) >= 12.49) and not cmd[1:].any(), 'cap or zero')
    pred, choices = pose.reconstruct(raw, gz, z, z, cmd, None)
    require(choices == {1:int(durations[1])}, 'mode mismatch')
    if treatment:
        np.testing.assert_allclose(pred[1:], y[:, :12, 0], atol=1.e-12, rtol=0)
    else:
        # Tolerance is needed for MuJoCo warm-start variables absent in the 20 ms records.
        np.testing.assert_allclose(x, src['records'][first-1:end], rtol=0, atol=1.e-7)
        np.testing.assert_allclose(y, src['target'][first:end], rtol=0, atol=1.e-7)
    amplitude = np.max(abs(pred[1:, :4] - raw[1:, :4]), axis=1)
    trim = np.zeros(len(y))
    if treatment:
        # Compare only against the original split output from these same measured inputs.
        trim[durations[1]:] = amplitude[durations[1]:]
    r = dict(plant_delta=np.max(abs(x-src['records'][first-1:end])),
             mit_delta=np.max(abs(y-src['target'][first:end])),
             max_trim=max(trim), peak_nm=max(p[0] for p in plant.effort),
             saturated_substeps=sum(p[2] for p in plant.effort),
             gyro_peak=max(abs(gz[1:])), height_loss_mm=(x[0,2]-x[:,2].min())*1000,
             wheel_ff=abs(y[:, -4:, 2]).max(), **summarize(x, [*goal[1],goal[2]]))
    return r, x, y


def pair(event):
    s, g = event['site'], event['group']
    src = inputs(s, g, 'shift')
    k, end = event['zero_ms']//20, event['end_ms']//20
    base = dict(site=s, group=g, step=event['step'], zero_ms=20*k, end_ms=20*end, first_ms=event['first_ms'])
    with rig():
        old, before, raw = simulate(src, k, end, False)
        new, after, changed = simulate(src, k, end, True)
    cut = event['first_ms']//20-k
    np.testing.assert_array_equal(before[:cut+1], after[:cut+1])
    np.testing.assert_array_equal(raw[:cut], changed[:cut])
    require(np.any(raw[cut,:4,0] != changed[cut,:4,0]), 'trigger clock')
    print(g,s,old['plant_delta'],old['max_relative_deg'],new['max_relative_deg'],old['goal_deg'],
          new['goal_deg'],new['last500_mm_s'],flush=True)
    rows, series = [], []
    for method, result, x in [('split', old, before), ('trim', new, after)]:
        rows.append(dict(**base, method=method, **result))
        goal = src['tasks'][int(src['obs'][k, 1])]
        w, a, b, c = x[:, 3:7].T
        yaw = np.unwrap(np.arctan2(2*(w*c+a*b), 1-2*(b*b+c*c)))
        err = np.rad2deg(np.arctan2(np.sin(yaw-goal[2]), np.cos(yaw-goal[2])))
        for j in range(len(x)):
            series.append(dict(site=s, group=g, method=method, elapsed_ms=20*j, ms=20*(k+j),
                goal_deg=err[j], goal_mm=np.linalg.norm(x[j,:2]-goal[1])*1000,
                yaw_delta_deg=np.rad2deg(yaw[j]-yaw[0]), wz=x[j,12],
                xy_mm_s=np.linalg.norm(x[j,7:9])*1000, spin=np.linalg.norm(x[j,10:13])))
    return rows, series


def run(events):
    with ProcessPoolExecutor(5) as pool:
        data = list(pool.map(pair, events))
    return [[row for batch in data for row in batch[i]] for i in (0, 1)]
