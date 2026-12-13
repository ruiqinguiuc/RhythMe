"""Activity label scheme and per-minute ground-truth labels of a synthetic trajectory.

The models use 16 activity classes = the 19 raw `act` labels with
    nap            -> relaxing       (most naps leave no sensor event; an auxiliary rest-type model separates them later)
    returning_home -> out_of_home
    socializing    -> dropped        (its minutes are ignored in training and scoring)
The six zones are used as they are. Also here: scores of a confusion matrix.
"""
import numpy as np
from common import paths_and_constants as C
from data_processing import sensor_minute_features as F

DROP = ['socializing']
MERGE = {'nap': 'relaxing', 'returning_home': 'out_of_home'}
ACTS16 = [a for a in C.ACTS if a not in DROP and a not in MERGE]
A16 = {a: i for i, a in enumerate(ACTS16)}
NA = len(ACTS16)                      # 16
IGN = 255
# 19 -> 16 (socializing -> IGN)
MAP19 = np.array([IGN if a in DROP else A16[MERGE.get(a, a)] for a in C.ACTS], np.uint8)


def minute_labels19(r):
    """Per-minute raw activity (19 labels) and zone (6): the class that covers >= 2/3 of the minute, otherwise 255."""
    m0, n = F.minute_grid(r)
    cuts = np.union1d(np.r_[r['a_start'], r['a_end'][-1]], (m0 + np.arange(n + 1)) * F.MIN)
    cuts = cuts[(cuts >= r['a_start'][0]) & (cuts <= r['a_end'][-1])]
    seg_s, seg_d = cuts[:-1], np.diff(cuts)
    mi = (seg_s // F.MIN - m0).astype(np.int64)
    ai = np.searchsorted(r['a_start'], seg_s, side='right') - 1
    out = []
    for lab, k in ((r['a_act'][ai], len(C.ACTS)), (r['a_loc'][ai], len(C.ZONES))):
        acc = np.bincount(mi * k + lab, weights=seg_d, minlength=n * k).reshape(n, k)
        y = acc.argmax(1).astype(np.uint8)
        y[acc.max(1) < F.MIN * 2 / 3] = IGN
        out.append(y)
    return out  # activity, zone


def minute_labels16(r):
    """Per-minute activity (16 classes, 2/3 rule applied AFTER merging; socializing or ambiguous -> 255) and zone."""
    m0, n = F.minute_grid(r)
    cuts = np.union1d(np.r_[r['a_start'], r['a_end'][-1]], (m0 + np.arange(n + 1)) * F.MIN)
    cuts = cuts[(cuts >= r['a_start'][0]) & (cuts <= r['a_end'][-1])]
    seg_s, seg_d = cuts[:-1], np.diff(cuts)
    mi = (seg_s // F.MIN - m0).astype(np.int64)
    ai = np.searchsorted(r['a_start'], seg_s, side='right') - 1
    lab = MAP19[r['a_act'][ai]].astype(np.int64)
    lab[lab == IGN] = NA                                    # temporary slot for the dropped class
    acc = np.bincount(mi * (NA + 1) + lab, weights=seg_d, minlength=n * (NA + 1)).reshape(n, NA + 1)
    y = acc.argmax(1).astype(np.uint8)
    y[(acc.max(1) < F.MIN * 2 / 3) | (y == NA)] = IGN
    k = len(C.ZONES)
    accz = np.bincount(mi * k + r['a_loc'][ai], weights=seg_d, minlength=n * k).reshape(n, k)
    yz = accz.argmax(1).astype(np.uint8)
    yz[accz.max(1) < F.MIN * 2 / 3] = IGN
    return y, yz


def gt_minute16(r):
    """Ground-truth activity (16 classes, socializing = 255) and zone at each minute midpoint (no 2/3 rule)."""
    m0, n = F.minute_grid(r)
    mid = (m0 + np.arange(n)) * F.MIN + F.MIN // 2
    ai = np.clip(np.searchsorted(r['a_start'], mid, side='right') - 1, 0, len(r['a_start']) - 1)
    return MAP19[r['a_act'][ai]], r['a_loc'][ai], r['a_act'][ai]


def cm_scores(cm):
    """Top-1, macro-F1, per-class precision / recall / F1 (in %) from a confusion matrix (rows = truth)."""
    cm = np.asarray(cm, float); tp = np.diag(cm)
    prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    present = cm.sum(1) > 0
    return dict(top1=100 * tp.sum() / cm.sum(), macro_f1=100 * f1[present].mean(), n=int(cm.sum()),
                f1=100 * f1, prec=100 * prec, rec=100 * rec)
