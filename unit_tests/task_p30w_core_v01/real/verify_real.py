"""Recheck saved D04–D07 output without importing any controller or simulator."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def heading(y):
    w, x, a, z = y[:, 3:7].T
    h = np.degrees(np.unwrap(np.arctan2(2*(x*a + w*z), 1-2*(a*a+z*z))))
    return h-h[0]


def rate_stats(a, name):
    t = a['board_ns']
    for i, (l, h) in enumerate(a['edges_ns']):
        # The two inner intervals exclude start and release. 50 Hz board-aligned samples.
        keep = (t >= l+10**9) & (t < h-10**9)
        label = ('D04','D05') if name == 'first' else ('D06','D07')
        for arm, series in [('实机', a['imu'][:, 5]), ('原厂存档', a['factory_sim'][:, 9]),
                            ('自主实测初态', a['observed_sim'][:, 9])]:
            y = series[keep]
            freq = np.fft.rfftfreq(4096,d=.02)
            spec = abs(np.fft.rfft((y-y.mean())*np.hanning(len(y)),4096))
            band = (freq >= 1) & (freq <= 6)
            peak = freq[band][np.argmax(spec[band])]
            print(f"{label[i]} {arm} n={len(y)}, mean={y.mean():.3f} rad/s, "
                  f"std={y.std():.3f} rad/s, peak={peak:.2f} Hz (1–6 Hz)")


def compare(folder, summary, pair):
    row = summary['pairs'][pair]
    path = folder/(pair+'.npz')
    if digest(path) != row['trace_sha256']:
        raise ValueError('saved trace changed')
    expected = 1142 if pair == 'first' else 1166
    with np.load(path, allow_pickle=False) as pack:
        a = dict(pack)
    t = a['board_ns']
    assert len(t) == expected and (np.diff(t) == 20_000_000).all()
    for stream in ('requested_ns', 'state_ns', 'imu_ns', 'target_ns'):
        assert (a[stream] <= t).all()
    filtered = a['request'][:, 2]
    for _ in range(2):
        filtered = np.convolve(filtered, np.full(10, .1))[:len(t)]
    np.testing.assert_allclose(filtered*1.3, a['u'][:, 2], atol=1e-12)
    assert np.count_nonzero(a['u'][:, :2]) == 0
    state = a['state']
    np.testing.assert_array_equal(state[0, :, 1], a['observed_sim'][0, 26:])
    np.testing.assert_array_equal(state[0, :, 0], a['observed_sim'][0, 10:26])
    ref = np.degrees(a['measured_yaw_rad'])
    traces = [(ref, a['imu'][:, 5])]
    for method in ('factory', 'observed', 'warm'):
        sim = a[method+'_sim']
        summary_row = row['results'][method]
        h = heading(sim)
        traces.append((h, sim[:, 9]))
        np.testing.assert_allclose(np.linalg.norm(h-ref)/np.sqrt(len(t)),
                                   summary_row['yaw_rmse_deg'], atol=1e-7)
        dq = sim[:, 26:] - state[:, :, 1]
        dq[:, :12] = sim[:, 10:22] - state[:, :12, 0]
        np.testing.assert_allclose(np.linalg.norm(dq, axis=0)/np.sqrt(len(t)),
                                   summary_row['leg_q_wheel_dq_rmse'], atol=1e-8)
        if method != 'factory':
            assert a[method+'_mit'].shape == (len(t), 16, 6)
            assert np.isfinite(a[method+'_mit']).all()
    print(pair, 'OK', len(t), 'ticks, 3 controllers/initializations, 16 axes')
    rate_stats(a, pair)
    return (t-t[0])*1e-9, (a['edges_ns']-t[0])*1e-9, traces


def plot(folder, windows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    plt.rcParams.update({'font.family': 'Noto Sans CJK JP', 'axes.unicode_minus': False,
                         'font.size': 10.5, 'axes.titleweight': 'bold'})
    fig, axes = plt.subplots(3, 2, figsize=(14.8, 9.2), sharex='col', sharey='row')
    fig.subplots_adjust(top=.815, left=.089, bottom=.123, right=.975, hspace=.20, wspace=.10)
    fig.text(.055, .938, 'P30W   /   同一速度输入下的连续转向', fontsize=20, weight='bold')
    fig.text(.055, .896, '实测仲裁按板时对齐，仿真共用原厂对照的因果整形速度。灰带标出回零与换向间隔。', color='#495466')
    palette = ['#1f2d42', '#9174ca', '#007b72', '#d86926']
    labels = ['实机 IMU', '原厂仿真存档', '自主 · 实测初态', '自主 · 预热']
    styles = ['-', '--', '-', ':']
    handles = [Line2D([0], [0], color=c, lw=2.2, ls=ls) for c, ls in zip(palette, styles)]
    fig.legend(handles, labels, loc='upper right', frameon=False, ncol=2,
               bbox_to_anchor=(.97, .978), columnspacing=1.5)
    for j, (t, edges, traces) in enumerate(windows):
        col = axes[:, j]
        col[0].set_title(('D04 左转   /   D05 右转', 'D06 左转   /   D07 右转')[j], pad=11, loc='left')
        for ax in col:
            for left, right in ((edges[0, 1], edges[1, 0]), (edges[1, 1], t[-1])):
                ax.axvspan(left, right, color='#e9edf2', alpha=.7, linewidth=0)
            ax.spines[['top','right','left','bottom']].set_visible(False)
            ax.grid(axis='y', color='#dae1eb', linewidth=.65)
            ax.tick_params(length=0, pad=5, labelcolor='#4e5f77')
            ax.set_xlim(0, t[-1])
            ax.axhline(0, color='#9aa7b9', linewidth=.75)
        for i in (3, 1, 2, 0):
            h, rate = traces[i]
            style = dict(color=palette[i], ls=styles[i], lw=1.5 if i != 3 else 1.8)
            col[0].plot(t, h, **style)
            if i:
                col[1].plot(t, h-traces[0][0], **style)
            col[2].plot(t, rate, **{**style, 'lw':.8})
        col[2].set_xlabel('窗口时间  /  s')
    for i, label in enumerate(('累计偏航  /  °', '仿真减实测  /  °', '机身角速度 Z  /  rad/s')):
        axes[i,0].set_ylabel(label, labelpad=8)
    fig.text(.055,.038, '每个窗口独立归零并解缠。实测初态只提供首帧关节位置、速度和 IMU 姿态、角速度，后续均由仿真反馈。', color='#495466')
    path = folder/'连续转向.png'
    with path.open('xb') as f:
        fig.savefig(f, dpi=145, format='png', facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    metrics = json.loads((root/'metrics.json').read_text())
    windows = [compare(root, metrics, pair) for pair in ('first','second')]
    if '--plot' in sys.argv[2:]:
        plot(root, windows)
