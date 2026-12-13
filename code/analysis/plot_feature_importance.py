"""Figure of the feature importance for routine-shift detection, by dimension and for the top daily features
(results/feature_importance.json from feature_importance.py) -> figures/feature_importance.png
usage: python analysis/plot_feature_importance.py [--top 15]
"""
import os, sys, json, argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch
from matplotlib.transforms import IdentityTransform
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C

INK, MUTED, GRID = '#191919', '#666666', '#e6e6e6'
# five hues of the reference palette that stay distinguishable for every pair (checked for colour-vision deficiency)
COLOR = {'Timing': '#257de0', 'Duration': '#00b894', 'Frequency': '#f2a600', 'Transition': '#008a17', 'Spatial pattern': '#ec4647'}
DPI = 200


def bars(ax, vals, colors, h=0.62, dy=0.0):
    """Horizontal bars from the baseline, square at the baseline and rounded at the data end (drawn in pixels)."""
    r0 = 4 / 96 * DPI
    for i, (v, c) in enumerate(zip(vals, colors)):
        (x0, y0), (x1, y1) = ax.transData.transform([(0, i + dy + h / 2), (v, i + dy - h / 2)])
        r = min(r0, (x1 - x0) / 2, (y1 - y0) / 2)
        p = Path([(x0, y0), (x1 - r, y0), (x1, y0), (x1, y0 + r), (x1, y1 - r), (x1, y1), (x1 - r, y1), (x0, y1), (x0, y0)],
                 [Path.MOVETO, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CURVE3, Path.CURVE3, Path.LINETO, Path.CLOSEPOLY])
        ax.add_patch(PathPatch(p, fc=c, ec='none', transform=IdentityTransform(), zorder=3))


def style(ax, n, xmax, title):
    ax.set_ylim(n - 0.5, -0.5); ax.set_xlim(0, xmax)
    ax.set_yticks([]); ax.tick_params(axis='x', colors=MUTED, labelsize=9, length=0)
    ax.xaxis.set_major_formatter(lambda v, _: f'{v:g}%')
    for sp in ('top', 'right', 'bottom'):
        ax.spines[sp].set_visible(False)
    ax.spines['left'].set_color('#bdbdbd'); ax.grid(axis='x', color=GRID, lw=0.7); ax.set_axisbelow(True)
    ax.set_title(title, loc='left', fontsize=11.5, color=INK, pad=10, fontweight='bold')


if __name__ == '__main__':
    from analysis import feature_importance as I
    ap = argparse.ArgumentParser(); ap.add_argument('--top', type=int, default=15)
    a = ap.parse_args()
    r = json.load(open(f'{C.RESULTS}/feature_importance.json'))
    for x in r['features']:
        x['dim'], x['label'] = I.describe(x['name'])           # wording of the labels lives in feature_importance.describe
    dims = sorted(r['dimensions'], key=lambda x: -x['share']); feats = r['features'][:a.top]; nf = len(r['features'])
    plt.rcParams['font.family'] = 'DejaVu Sans'
    fig = plt.figure(figsize=(13, 7.3), dpi=DPI)
    axd = fig.add_axes([0.125, 0.095, 0.25, 0.725]); axf = fig.add_axes([0.655, 0.095, 0.225, 0.725])

    dv = [100 * x['share'] for x in dims]; DY = -0.30
    style(axd, len(dims), max(dv) * 1.05, 'By dimension')
    fv = [100 * x['share'] for x in feats]
    style(axf, len(feats), max(fv) * 1.05, f'Top {len(feats)} of the {nf} daily features')
    fig.canvas.draw()                                         # axes are final from here on: the bars are drawn in pixels
    bars(axd, dv, [COLOR[x['dim']] for x in dims], h=0.26, dy=DY); bars(axf, fv, [COLOR[x['dim']] for x in feats])
    for i, x in enumerate(dims):
        y = i + DY
        axd.annotate(x['dim'], (0, y), xytext=(-8, 6), textcoords='offset points', ha='right', va='center', fontsize=10.5, color=INK)
        axd.annotate(f"{x['n_features']} features", (0, y), xytext=(-8, -7), textcoords='offset points', ha='right', va='center', fontsize=8.5, color=MUTED)
        axd.annotate(f'{dv[i]:.0f}%', (dv[i], y), xytext=(6, 6), textcoords='offset points', ha='left', va='center', fontsize=10.5, color=INK,
                     fontweight='bold', annotation_clip=False)
        axd.annotate(f"{100 * x['per_feature']:.2f}% per feature", (dv[i], y), xytext=(6, -7), textcoords='offset points', ha='left', va='center',
                     fontsize=8.5, color=MUTED, annotation_clip=False)
        top = [z for z in r['features'] if z['dim'] == x['dim']][:3]
        for k, z in enumerate(top):                           # the dimension's three most important features
            axd.annotate(f"{z['label']}   {100 * z['share']:.1f}%", (0, i - 0.06 + 0.15 * k), xytext=(5, 0), textcoords='offset points',
                         ha='left', va='center', fontsize=8.5, color=MUTED, annotation_clip=False,
                         bbox=dict(boxstyle='square,pad=0.1', fc='white', ec='none'), zorder=4)
    for i, x in enumerate(feats):
        axf.annotate(x['label'], (0, i), xytext=(-8, 0), textcoords='offset points', ha='right', va='center', fontsize=10, color=INK)
        axf.annotate(f'{fv[i]:.1f}%', (fv[i], i), xytext=(6, 0), textcoords='offset points', ha='left', va='center', fontsize=10, color=INK,
                     fontweight='bold', annotation_clip=False)
        axf.annotate(x['dim'], (fv[i], i), xytext=(44, 0), textcoords='offset points', ha='left', va='center', fontsize=8.5, color=MUTED,
                     annotation_clip=False)
    fig.text(0.02, 0.96, 'Which daily features drive routine-shift detection', fontsize=15, color=INK, fontweight='bold', va='center')
    fig.text(0.02, 0.915, 'Share of the total feature importance for the model\'s "persistent shift" output  '
                          f'(mean |SHAP| over {r["n_days"]:,} days of held-out homes; 1,000 synthetic trajectories, HAR timeline)',
             fontsize=9.5, color=MUTED, va='center')
    fig.text(0.02, 0.028, 'Under each dimension: its three most important features. A dimension total grows with its number of features; "per feature" is the average share of one of them '
                          f'({100 / nf:.2f}% if all {nf} features counted equally).', fontsize=8.5, color=MUTED, va='center')
    out = f'{C.FIGURES}/feature_importance.png'
    fig.savefig(out, dpi=DPI); print(out)
