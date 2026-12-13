"""Personal fine-tuning of the HAR models: continue boosting a cross-home LightGBM model (trained without the home) on
labelled minutes of that home.

    ft_rows    : sampled labelled minutes of one trajectory with their features
    fit        : continue a multi-class model (activity or zone) for a number of extra rounds
    fit_binary : continue the binary rest-type model (nap vs other relaxing)
The recipe used by the study (40,000 labelled minutes of one baseline trajectory, 40 extra rounds, room-level features)
was selected in an earlier round on the 10 held-out homes of fold 0.
"""
import zlib
import numpy as np
import lightgbm as lgb
from data_processing import parse_raw_trajectories as RAW, sensor_minute_features as F, activity_labels as V

P = dict(objective='multiclass', learning_rate=0.1, num_leaves=63, min_data_in_leaf=50, feature_fraction=0.8,
         bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, max_bin=127, seed=2026, verbose=-1, num_threads=2)


def ft_rows(home, scen, n, days=None):
    """n sampled labelled minutes of one trajectory (optionally only its first `days` days): features (room-level and
    raw-sensor columns), activity (16 classes), zone, raw activity label (19)."""
    r = RAW.load_raw(home, scen)
    m0, nmin = F.minute_grid(r)
    lim = nmin if days is None else min(nmin, int(days * 1440))
    rng = np.random.default_rng(zlib.crc32(f'pers_{home}__{scen}'.encode()))
    pick = np.sort(rng.choice(lim, size=min(n, lim), replace=False))
    y, yz = V.minute_labels16(r)
    b = F.Bursts(r, home)
    X, names, _ = F.burst_minute_features(r, b, pick, K=2, G=5, use_zone=True, use_sens=True)
    return X, y[pick], yz[pick], V.minute_labels19(r)[0][pick]


def fit(X, y, k, init, rounds, lr=0.1, threads=2):
    ok = y != V.IGN
    Xa, ya = X[ok], y[ok].astype(int)
    miss = np.setdiff1d(np.arange(k), np.unique(ya)); w = np.ones(len(ya))
    if len(miss):   # continued training needs every class present: pad with near-zero-weight rows
        Xa = np.concatenate([Xa, np.repeat(Xa[:1], len(miss), 0)]); ya = np.r_[ya, miss]; w = np.r_[w, np.full(len(miss), 1e-6)]
    return lgb.train(dict(P, num_class=k, learning_rate=lr, num_threads=threads), lgb.Dataset(Xa, ya, weight=w), rounds, init_model=init)


def fit_binary(X, y, init, rounds, threads=2):
    """Continue boosting a binary model (auxiliary rest-type model)."""
    return lgb.train(dict(P, objective='binary', num_threads=threads), lgb.Dataset(X, y.astype(int)), rounds, init_model=init)
