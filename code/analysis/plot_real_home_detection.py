"""Figure of the real-home detection: daily P(shift) of the four real homes with the reported changes
(results/real_homes_detection.json) -> figures/real_home_detection.png
usage: python analysis/plot_real_home_detection.py
"""
import os, sys, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C

BLUE, GREY, INK, MUTED, GRID = '#2563c9', '#9aa0a6', '#1f2328', '#5f6368', '#e3e5e8'
ORDER = ['hh120', 'tm010', 'hh115', 'hh113']
D = lambda s: np.datetime64(s, 'D')
ONE = np.timedelta64(1, 'D')

if __name__ == '__main__':
    res = json.load(open(f'{C.RESULTS}/real_homes_detection.json'))
    main = 'ft' if 'ft' in res[ORDER[0]] else 'ann'
    fig, axes = plt.subplots(len(ORDER), 1, figsize=(11.5, 10.5), dpi=150)
    plt.rcParams['font.family'] = 'DejaVu Sans'
    for ax, h in zip(axes, ORDER):
        r = res[h]; m = r['meta']; o = r[main]
        dates = np.array(m['dates'], 'datetime64[D]'); use = np.array(o['use'])
        inb = np.isin(dates, np.array(m['base'], 'datetime64[D]'))
        ps = np.array(o['p_shift'], float)                                # None (unoccupied day) -> nan
        p = np.where(use, ps, np.nan)                                     # scored days; unoccupied days leave a gap
        pb = np.where(inb | np.r_[False, inb[:-1]], ps, np.nan)           # baseline days (not scored), drawn pale
        # baseline and unoccupied days
        ax.axvspan(dates[1], D(m['base_end_date']), color='#eef0f2', lw=0, zorder=0)
        for u in m['unoccupied']:
            ax.axvspan(D(u), D(u) + ONE, color='#f6e7c8', lw=0, zorder=0)
        for s in o['segments']:
            ax.axvspan(D(s['start']), D(s['end']) + ONE, ymin=0.965, ymax=1.0, color=BLUE, lw=0, zorder=1)
        if 'ann' in r and main != 'ann':
            pa = np.where(np.array(r['ann']['use']), np.array(r['ann']['p_shift'], float), np.nan)
            ax.plot(dates, pa, color=GREY, lw=1.0, zorder=2, label='from the annotated activities (reference)')
        ax.plot(dates, pb, color=BLUE, lw=1.2, alpha=0.3, zorder=3)
        ax.plot(dates, p, color=BLUE, lw=1.6, zorder=3, label='from the sensor events (HAR fine-tuned on the baseline)' if main == 'ft' else 'from the annotated activities')
        ax.axhline(o['tau'], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        span = int((dates[-1] - dates[1]) / ONE)
        for key, lk in (('onset', 'label'), ('second', 'second_label')):
            if key in m['truth']:
                x = D(m['truth'][key]); right = (x - dates[1]) / ONE < 0.8 * span
                ax.axvline(x, color=INK, lw=1.2, zorder=4)
                ax.annotate(m['truth'][lk], (x, 0.30 if key == 'onset' else 0.07), xytext=(5 if right else -5, 0), textcoords='offset points',
                            ha='left' if right else 'right', va='center', fontsize=8.5, color=INK,
                            bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=0.85), zorder=5)
        ax.set_ylim(0, 1.06); ax.set_xlim(dates[1], dates[-1] + ONE)
        ax.set_yticks([0, 0.5, 1.0]); ax.tick_params(colors=MUTED, labelsize=9, length=0)
        for sp in ('top', 'right', 'left'):
            ax.spines[sp].set_visible(False)
        ax.spines['bottom'].set_color(GRID); ax.grid(axis='y', color=GRID, lw=0.6); ax.set_axisbelow(True)
        ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1 if span < 200 else 2))
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y' if span >= 200 else '%d %b'))
        if span < 200:
            ax.xaxis.set_major_locator(mdates.WeekdayLocator(byweekday=0, interval=1))
        verdict = (f"persistent shift detected, onset estimated {o['onset']}, alarm on {o['alarm']}" if o['detected'] else 'no persistent shift detected')
        ax.set_title(f"{h}: {verdict}", loc='left', fontsize=11, color=INK, pad=6)
        ax.set_ylabel('P(shift)', fontsize=9, color=MUTED)
        if h == ORDER[0]:
            ax.legend(loc='lower right', fontsize=8.5, frameon=False, labelcolor=MUTED)
    fig.suptitle('Daily probability of a persistent shift in the four real homes', x=0.065, ha='left', fontsize=13, color=INK, y=0.992)
    fig.text(0.065, 0.968, 'Grey band: personal baseline (first 28 occupied days; pale line, not scored). Sand: home unoccupied (not scored). Dashed: detection threshold. '
                           'Black line: reported event.\nBlue bar on top: 7 or more consecutive days above the threshold (a detected persistent shift).',
             fontsize=8.5, color=MUTED, va='top')
    fig.text(0.5, 0.008, 'Date (day windows run from 04:00 to 04:00)', ha='center', fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0.03, 0.02, 1, 0.965), h_pad=1.6)
    out = f'{C.FIGURES}/real_home_detection.png'
    fig.savefig(out); print(out)
