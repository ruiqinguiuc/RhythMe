"""Day-state model: every day of a trajectory is classified as 0 normal variability / 1 persistent shift / 2 temporary
disturbance, from the personal-baseline z-scores of its daily features.

LightGBM on window summaries of the z-scores, scored out of fold (5 folds by household):
    retrospective : the day, trailing and leading 7 / 14 / 28-day windows, and whole-record context (mean of all days
                    before / after the day, offline change-point). The main model: it labels a record in hindsight.
    causal        : the day and trailing windows only (what is known on the day itself); used for the alarm-delay analysis.
MAIN holds the settings of the main model (600 rounds, 31 leaves, selected in an earlier round on 700 trajectories).
"""
import time
import numpy as np
from common import paths_and_constants as C, household_folds as D
from modeling import (personal_baseline_normalization as SD, rolling_stats_and_changepoint as M,
                      daily_feature_dataset as VD)

B = VD.B
STATES = ['normal', 'shift', 'temporary']
MAIN = dict(rounds=600, w_temp=1.0, params=dict(num_leaves=31))     # settings of the main (retrospective) model


# ------------------------------------------------------------------------------------------------
# data
# ------------------------------------------------------------------------------------------------
def prep(sources, base=B):
    """Daily z-scores of all trajectories and what the models and the scoring need.
    Z: features z-scored against the trajectory's own first `base` days; use: the scored days (valid, after the baseline);
    hf: cross-validation fold of the trajectory's home; lab, ss, st, valid, meta, Bg, names: see daily_feature_dataset.load_all."""
    X, names, lab, ss, st, valid, meta, Bg = VD.load_all(tuple(sources))
    Z, mu, sc = SD.normalise(X, valid, B=base)
    fold_of = D.home_folds()
    hf = np.array([fold_of[C.HOMES[h]] for h in meta['home']])
    T = Z.shape[1]
    use = valid & (np.arange(T)[None, :] >= base)
    return dict(Z=Z, names=names, lab=lab, ss=ss, st=st, valid=valid, meta=meta, Bg=Bg, hf=hf, use=use, base=base)


def lead_mean(Z, w):
    """Mean over the w days starting at t (leading window)."""
    return M.roll_mean(Z[:, ::-1], w)[:, ::-1]


def lead_median(Z, w):
    return M.roll_median(np.ascontiguousarray(Z[:, ::-1]), w)[:, ::-1]


def _top5(x):
    return np.sort(np.abs(x), 2)[:, :, -5:].mean(2)


def ctx_feats(Z, valid):
    """Whole-trajectory context for retrospective labelling: mean of z over all days up to t and over all days from t on,
    their magnitudes and contrast, and the offline single change-point (signed distance to it, its gain)."""
    R, T, F = Z.shape
    v = valid[:, :, None].astype(np.float32)
    cs = np.cumsum(Z * v, 1, dtype=np.float64); cn = np.cumsum(v, 1, dtype=np.float64)
    e_past = (cs / np.maximum(cn, 1)).astype(np.float32)
    tot = cs[:, -1:]; ntot = cn[:, -1:]
    e_fut = ((tot - cs + Z * v) / np.maximum(ntot - cn + v, 1)).astype(np.float32)
    gain, cp = M.binseg_single(Z, valid)
    day = np.arange(T)[None, :]
    sc = [_top5(e_past), _top5(e_fut), _top5(e_fut - e_past), np.sqrt((e_fut ** 2).mean(2)), np.sqrt(((e_fut - e_past) ** 2).mean(2)),
          (day - cp[:, None]) / 100.0, np.repeat(np.log1p(gain)[:, None], T, 1)]
    return np.concatenate([e_past, e_fut, np.stack(sc, 2).astype(np.float32)], 2)


def win_feats(Z, mode='bi', look=28, agg=True):
    """Window summaries of z around every day.
    causal: the day, trailing 7/14/28-day means, trailing 28-day median.
    bi    : + leading 7/14/28-day means and 28-day median (limited to `look` days ahead) and a centred 7-day mean.
    agg   : + feature-agnostic magnitudes (mean of the 5 largest |.| and RMS of each block, and of the contrasts
            day - trailing median, day - leading median, leading median - trailing median): "how unusual", not "which habit"."""
    T = Z.shape[1]
    p7, p14, p28, pm28 = M.roll_mean(Z, 7), M.roll_mean(Z, 14), M.roll_mean(Z, 28), M.roll_median(Z, 28)
    blocks = [Z, p7, p14, p28, pm28]
    mags = [Z, p7, p28, pm28, Z - pm28]
    if mode == 'bi' and look > 0:
        f7, f14, f28 = lead_mean(Z, min(7, look + 1)), lead_mean(Z, min(14, look + 1)), lead_mean(Z, min(28, look + 1))
        fm28 = lead_median(Z, min(28, look + 1))
        h = min(3, look)
        c = np.cumsum(np.pad(Z, ((0, 0), (4, h), (0, 0))), 1, dtype=np.float64)   # padded index of day t is t + 4
        c7 = ((c[:, 4 + h:4 + h + T] - c[:, :T]) / (4 + h)).astype(np.float32)     # mean over days t-3 .. t+h
        blocks += [f7, f14, f28, fm28, c7]
        mags += [f7, f28, fm28, c7, Z - fm28, c7 - pm28, c7 - fm28, fm28 - pm28]
    if agg:
        blocks.append(np.stack([_top5(m) for m in mags] + [np.sqrt((m ** 2).mean(2)) for m in mags], 2).astype(np.float32))
    return np.concatenate(blocks, 2)


# ------------------------------------------------------------------------------------------------
# models
# ------------------------------------------------------------------------------------------------
LGB_P = dict(objective='multiclass', num_class=3, learning_rate=0.05, num_leaves=31, min_data_in_leaf=100,
             feature_fraction=0.3, bagging_fraction=0.7, bagging_freq=1, lambda_l2=5.0, max_bin=63, verbose=-1,
             num_threads=6, seed=0)


def fit_lgb(Ftr, ytr, Fte, rounds=300, w_temp=1.0, params=None):
    import lightgbm as lgb
    w = np.where(ytr == 2, w_temp, 1.0)
    m = lgb.train(dict(LGB_P, **(params or {})), lgb.Dataset(Ftr, ytr, weight=w), rounds)
    return m.predict(Fte), m


def run_model(name, d, rounds=300, w_temp=1.0, params=None, save_as=None, verbose=True, stride=2):
    """Out-of-fold class probabilities P[trajectory, day, 3] of the model `name` ('retrospective' or 'causal').
    Training days: the scored days of the training homes; of every `stride` consecutive days one is used (neighbouring
    days are nearly identical), but every temporary day is kept.
    save_as: source name ('har', 'oracle'); the model of every fold is written to trained_models/day_state_<save_as>_fold<f>.txt."""
    assert name in ('retrospective', 'causal'), name
    Z, lab, use, hf = d['Z'], d['lab'], d['use'], d['hf']
    R, T, Fd = Z.shape
    P = np.zeros((R, T, 3), np.float32)
    t0 = time.time()
    Fw = win_feats(Z, 'causal' if name == 'causal' else 'bi')
    if name == 'retrospective':
        Fw = np.concatenate([Fw, ctx_feats(Z, d['valid'])], 2)
    for f in range(5):
        te = hf == f; tr = ~te
        m_fit = use & tr[:, None]
        if stride > 1:
            m_fit[:, np.arange(T) % stride != 0] &= (lab[:, np.arange(T) % stride != 0] == 2)   # keep every temporary day
        p, mdl = fit_lgb(Fw[m_fit], lab[m_fit], Fw[te].reshape(-1, Fw.shape[2]), rounds=rounds, w_temp=w_temp, params=params)
        if save_as:
            mdl.save_model(C.day_state_model_path(save_as, f))
        P[te] = p.reshape(te.sum(), T, 3)
        if verbose:
            print(f'   {name} fold {f} {round(time.time() - t0)}s', flush=True)
    return P


# ------------------------------------------------------------------------------------------------
# evaluation
# ------------------------------------------------------------------------------------------------
def day_metrics(pred, lab, use):
    y = lab[use].astype(int); p = pred[use].astype(int)
    cm = np.bincount(y * 3 + p, minlength=9).reshape(3, 3)
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    out = dict(acc=float(tp.sum() / cm.sum()), macro_f1=float(f1.mean()), bal_acc=float(rec.mean()), cm=cm.tolist())
    for i, s in enumerate(STATES):
        out[f'prec_{s}'] = float(prec[i]); out[f'rec_{s}'] = float(rec[i]); out[f'f1_{s}'] = float(f1[i])
    return out


def min_duration(pred, k, use):
    """Persistence rule: a predicted shift segment shorter than k days is relabelled temporary."""
    if k <= 1:
        return pred
    out = pred.copy()
    for i in range(len(pred)):
        s = (pred[i] == 1) & use[i]
        d = np.diff(np.r_[0, s.astype(np.int8), 0]); a, b = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
        for x, y in zip(a, b):
            if y - x < k:
                out[i, x:y] = 2
    return out


def summarise(P, d, k=1):
    pred = min_duration(P.argmax(2), k, d['use'])
    return day_metrics(pred, d['lab'], d['use'])
