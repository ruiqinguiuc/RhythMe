"""Daily feature tensors of all trajectories (processed_data/daily_features) and the ground truth of the behaviour
change of every trajectory with a persistent shift."""
import numpy as np
from common import paths_and_constants as C
from data_processing import daily_routine_features as VR
from modeling import personal_baseline_normalization as SD

ND = 367                   # largest number of day windows of a trajectory
B = C.BASE_DAYS            # personal baseline: the first B days of every trajectory
THETA = 0.5                # a behaviour counts as changed when its mean shift is >= THETA baseline SDs in the named direction


def load_all(sources=('har',)):
    """Arrays over [trajectory, day window] for all 1,000 trajectories.
    sources: 'har' (daily features from the HAR timeline) and / or 'oracle' (ground-truth timeline), concatenated in order.
    Returns X (features, NaN where missing), feature names, lab (0 normal / 1 shift / 2 temporary), s_shift, s_temp,
    valid (complete day windows with features), meta (per trajectory: home index, scenario kind and name, batch) and
    Bg (ground-truth daily value of the six behaviour indices)."""
    runs = C.all_runs(); R = len(runs)
    X = None; names = []
    lab = np.zeros((R, ND), np.int8); ss = np.zeros((R, ND), np.float32); st = np.zeros((R, ND), np.float32)
    valid = np.zeros((R, ND), bool); Bg = np.full((R, ND, 6), np.nan, np.float32)
    for i, (h, s) in enumerate(runs):
        d = np.load(f'{C.DAILY}/{h}__{s}.npz')
        x = np.concatenate([d[f'X_{src}'] for src in sources], 1)
        if X is None:
            X = np.full((R, ND, x.shape[1]), np.nan, np.float32)
            for src in sources:
                names += [f'a:{n}' for n in d[f'names_{src}']]
        n = len(x)
        X[i, :n] = x; lab[i, :n] = d['label']; ss[i, :n] = d['s_shift']; st[i, :n] = d['s_temp']; Bg[i, :n] = d['B_gt']
        valid[i, :n] = (d['cover'] >= 0.95) & ~np.all(np.isnan(x), 1)
    meta = dict(runs=runs, home=np.array([C.HOMES.index(h) for h, s in runs]), kind=np.array([C.scen_kind(s) for h, s in runs]),
                name=np.array([C.scen_name(s) for h, s in runs]), batch=np.array([C.scen_batch(s) for h, s in runs]))
    return X, names, lab, ss, st, valid, meta, Bg


def behaviour_truth(Bg, lab, valid, theta=THETA):
    """Per trajectory with a persistent shift: signed effect of each of the six behaviours (baseline-SD units, mean over the
    true shift days), the set of changed behaviours (effect >= theta) and the main one (largest effect; 6 = none of the six)."""
    Zb, _, _ = SD.normalise(Bg, valid & ~np.isnan(Bg).any(2), B=B)
    R = len(lab); eff = np.full((R, 6), np.nan, np.float32)
    for i in range(R):
        d = (lab[i] == 1) & valid[i]
        if d.sum() >= 3:
            eff[i] = VR.BSIGN * Zb[i, d].mean(0)
    changed = eff >= theta
    main = np.where(np.isnan(eff).any(1), -1, np.where(changed.any(1), np.nan_to_num(eff, nan=-9).argmax(1), 6))
    return eff, changed, main
