"""Figure of the day-state confusion matrix (normal / persistent shift / temporary disturbance) from
results/routine_shift_<source>.json -> figures/day_state_confusion_matrix.png
usage: python analysis/plot_day_state_confusion_matrix.py [--source har]
"""
import os, sys, json, argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C

INK, MUTED = '#191919', '#666666'
BLUES = ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e']
NAMES = ['Normal', 'Persistent shift', 'Temporary disturbance']

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--source', default='har')
    a = ap.parse_args()
    m = json.load(open(f'{C.RESULTS}/routine_shift_{a.source}.json')); d = m['day_all']
    cm = np.array(d['cm'], float); n = cm.sum(1); pct = 100 * cm / n[:, None]; prec = 100 * np.diag(cm) / cm.sum(0)
    plt.rcParams['font.family'] = 'DejaVu Sans'
    fig = plt.figure(figsize=(8.2, 6.5), dpi=200)
    ax = fig.add_axes([0.285, 0.115, 0.675, 0.62])
    ax.imshow(pct, cmap=LinearSegmentedColormap.from_list('blues', BLUES), vmin=0, vmax=100, aspect='auto')
    for i in range(3):
        for j in range(3):
            col = 'white' if pct[i, j] > 55 else INK
            ax.text(j, i - 0.07, f'{pct[i, j]:.1f}%', ha='center', va='center', fontsize=17, fontweight='bold', color=col)
            ax.text(j, i + 0.2, f'{int(cm[i, j]):,} days', ha='center', va='center', fontsize=9.5, color=col)
        ax.annotate(NAMES[i], (-0.5, i), xytext=(-10, 7), textcoords='offset points', ha='right', va='center', fontsize=11, color=INK)
        ax.annotate(f'{int(n[i]):,} days', (-0.5, i), xytext=(-10, -8), textcoords='offset points', ha='right', va='center', fontsize=9, color=MUTED)
        ax.annotate(NAMES[i], (i, -0.5), xytext=(0, 9), textcoords='offset points', ha='center', va='bottom', fontsize=11, color=INK)
        ax.annotate(f'Precision {prec[i]:.1f}%', (i, 2.5), xytext=(0, -10), textcoords='offset points', ha='center', va='top', fontsize=9.5, color=MUTED)
    for b in (0.5, 1.5):                                      # surface gap between the cells
        ax.axhline(b, color='white', lw=3, zorder=3); ax.axvline(b, color='white', lw=3, zorder=3)
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    fig.text(0.6225, 0.815, 'Predicted state', ha='center', va='center', fontsize=10.5, color=MUTED)
    fig.text(0.03, 0.425, 'True state', ha='center', va='center', rotation=90, fontsize=10.5, color=MUTED)
    fig.text(0.03, 0.955, 'Outcome 1: day-state confusion matrix', fontsize=15, fontweight='bold', color=INK, va='center')
    fig.text(0.03, 0.905, f"Accuracy {100 * d['acc']:.1f}%, macro-F1 {d['macro_f1']:.2f} on {m['n_days']:,} days of held-out homes "
                          f"({m['n_runs']:,} synthetic trajectories, {m['base']}-day baseline)", fontsize=9.5, color=MUTED, va='center')
    fig.text(0.03, 0.873, 'Each row sums to 100%: where the days of a true state end up (the diagonal is the recall).', fontsize=9.5, color=MUTED, va='center')
    out = f'{C.FIGURES}/day_state_confusion_matrix{"" if a.source == "har" else "_" + a.source}.png'
    fig.savefig(out, dpi=200); print(out)
