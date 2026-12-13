"""From day-state probabilities to trajectory-level results: is there a persistent shift, when did it start, which
behaviour changed.

Input: day-state probabilities P[trajectory, day, 3] (day_state_model.py) and the daily z-scores.
    detection : a trajectory is flagged when P(shift) exceeds a threshold tau on k consecutive days; tau is set so that a
                share `fa` (5 %) of the 100 baseline trajectories is flagged
    onset     : first day of that run, walked back while P(shift) > 0.5 ('segment'); the offline single change-point of
                the z-scores is reported as a reference ('binseg')
    behaviour : main behaviour change among six (more daytime sleep, less night sleep, more toileting, fewer outings,
                more morning outings, more eating occasions) or "none of the six", from the change signature = mean z
                over the predicted shift days; methods `proxy` and `hybrid2`, see behaviour_models
    condition : scenario type of the trajectory (42 types with a persistent shift), logistic regression on the signature
                (reference only)
"""
import warnings
import numpy as np
from data_processing import daily_routine_features as VR
from modeling import rolling_stats_and_changepoint as M, daily_feature_dataset as VD
warnings.filterwarnings('ignore')

# daily features that measure the six behaviours directly (same order as daily_routine_features.BEHAVIOURS)
PROXY = ['a:nap_plus_daytime_sleep', 'a:main_sleep_len', 'a:n_toilet_total', 'a:n_out_of_home', 'a:out_morn', 'a:n_meals_total']


def signature(Z, mask, valid, first=None):
    """Mean z over the masked days (optionally only the first `first` of them). Returns (S, ok)."""
    R, T, F = Z.shape
    Sg = np.zeros((R, F), np.float32); ok = np.zeros(R, bool)
    for i in range(R):
        dd = np.flatnonzero(mask[i] & valid[i])
        if len(dd) >= 3:
            ok[i] = True; Sg[i] = Z[i, dd[:first] if first else dd].mean(0)
    return Sg, ok


def detect(P, d, k, fa=0.05, tau=None, back=0.5):
    """Persistent-shift flag per trajectory: P(shift) > tau on k consecutive days.
    tau = `tau` if given, else the value at which a share `fa` of the 100 baseline trajectories is flagged.
    Returns (estimated onset day or -1, tau, boolean day mask of shift days)."""
    use = d['use']; kind = d['meta']['kind']
    s = np.where(use, P[:, :, 1], -np.inf)
    pm = s.copy()                                   # pm[t] = min of s over days t-k+1 .. t
    for j in range(1, k):
        pm[:, j:] = np.minimum(pm[:, j:], s[:, :-j])
    pm[:, :d['base'] + k - 1] = -np.inf
    if tau is None:
        base = np.isin(kind, ['baseline_clean', 'baseline_temp'])
        tau = float(np.quantile(pm[base].max(1), 1 - fa))
    hit = pm > tau
    seg = np.where(hit.any(1), hit.argmax(1) - (k - 1), -1)
    # onset: walk back from the start of the flagged run while P(shift) stays above `back` (hysteresis)
    for i in np.flatnonzero(seg >= 0):
        t = seg[i]
        while t > d['base'] and s[i, t - 1] > back:
            t -= 1
        seg[i] = t
    return seg, tau, s > min(tau, back)


def rule(eff, theta):
    ch = eff >= theta
    return np.where(ch.any(1), eff.argmax(1), 6), ch


def behaviour_models(Str, Ste, tr, te, eff_gt, changed_gt, theta, methods, names):
    """Main behaviour change of the trajectories `te` from their change signatures Ste. Learned parts are fitted on the
    trajectories `tr` (signatures Str over their true shift days). Returns {method: (main behaviour, changed flags)}.
        proxy   : every behaviour by its own daily feature (signed mean z over the shift days); a behaviour counts as
                  changed when the effect is >= theta, the largest effect is the main change (the rule of the ground truth)
        hybrid2 : the five behaviours the sensors measure directly as in `proxy`. Daytime sleep (most added naps leave
                  no sensor event) from the whole signature: a binary classifier decides whether it changed, a regressor
                  gives its effect size for the comparison with the other five. This is the reported method."""
    import lightgbm as lgb
    out = {}
    for m in methods:
        assert m in ('proxy', 'hybrid2'), m
        E = np.zeros((int(te.sum()), 6), np.float32)
        for j, nm in enumerate(PROXY):
            if j > 0 or m == 'proxy':
                E[:, j] = VR.BSIGN[j] * Ste[te][:, names.index(nm)]
        if m == 'hybrid2':
            pb = dict(learning_rate=0.05, num_leaves=7, min_data_in_leaf=5, feature_fraction=0.3, lambda_l2=2.0, verbose=-1, num_threads=4, seed=1)
            flag = lgb.train(dict(pb, objective='binary'), lgb.Dataset(Str[tr], changed_gt[tr][:, 0].astype(int)), 200).predict(Ste[te]) > 0.5
            reg = lgb.train(dict(pb, objective='regression'), lgb.Dataset(Str[tr], eff_gt[tr][:, 0]), 300).predict(Ste[te])
            E[:, 0] = np.where(flag, np.maximum(reg, theta), np.minimum(reg, theta - 1e-3))
        out[m] = rule(E, theta)
    return out


def run(d, P, k=7, theta=VD.THETA, methods=('proxy', 'hybrid2'), verbose=True, conditions=True, fa=0.05, tau=None):
    """Detection, onset, main behaviour change and related condition for all trajectories.
    d: output of day_state_model.prep; P: day-state probabilities [trajectory, day, 3]; k: persistence (consecutive days);
    fa / tau: see detect. Learned parts are cross-fitted with the household folds of d."""
    Z, lab, valid, use, hf, meta, names = d['Z'], d['lab'], d['valid'], d['use'], d['hf'], d['meta'], d['names']
    R, T, F = Z.shape
    has = (lab == 1).any(1); onset = np.where(has, (lab == 1).argmax(1), -1)
    kind = meta['kind']; name = meta['name']
    seg, tau, above = detect(P, d, k, fa, tau)
    det = seg >= 0
    pred = np.where(above, 1, 0)
    # ---- detection ---------------------------------------------------------------------------
    res = dict(k=k, tau=tau, fa=fa, n_shift=int(has.sum()), detected=float(det[has].mean()),
               false_clean=float(det[kind == 'baseline_clean'].mean()), false_temp_baseline=float(det[kind == 'baseline_temp'].mean()),
               false_temp_only_health=float(det[~has & (kind == 'health')].mean()), false_all_noshift=float(det[~has].mean()))
    # ---- onset -------------------------------------------------------------------------------
    est = {'segment': seg}
    _, cp = M.binseg_single(Z, valid)
    est['binseg'] = np.where(det, cp, -1)
    sel = has & det
    for nm, e in est.items():
        err = (e - onset)[sel]
        res[f'onset_{nm}'] = dict(median_abs=float(np.median(np.abs(err))), mean_abs=float(np.abs(err).mean()), bias_median=float(np.median(err)),
                                  within3=float((np.abs(err) <= 3).mean()), within7=float((np.abs(err) <= 7).mean()),
                                  within14=float((np.abs(err) <= 14).mean()), within30=float((np.abs(err) <= 30).mean()))
    res['onset_err'] = np.where(sel, seg - onset, np.nan).tolist()
    # ---- behaviour change ----------------------------------------------------------------------
    eff_gt, changed_gt, main_gt = VD.behaviour_truth(d['Bg'], lab, valid, theta)
    S_true, ok_true = signature(Z, lab == 1, valid)
    day = np.arange(T)[None, :]
    S_pred, ok_pred = signature(Z, (pred == 1) & (day >= seg[:, None]), use)
    preds = {}
    for win, Ste, okte in (('true', S_true, ok_true), ('pred', S_pred, ok_pred & det)):
        for m in methods:
            preds[(win, m)] = (np.full(R, -1), np.zeros((R, 6), bool))
        for f in range(5):
            tr = has & ok_true & (hf != f); te = has & okte & (hf == f)
            if te.sum() == 0:
                continue
            o = behaviour_models(S_true, Ste, tr, te, eff_gt, changed_gt, theta, methods, names)
            for m, (mn, fl) in o.items():
                preds[(win, m)][0][te] = mn; preds[(win, m)][1][te] = fl
    beh = {}
    for (win, m), (mn, fl) in preds.items():
        y = main_gt[has]; p = mn[has]; got = p >= 0
        six = y < 6
        e = dict(acc_all=float((p == y).mean()), acc_detected=float((p[got] == y[got]).mean()), n_detected=int(got.sum()),
                 acc_six=float((p[six] == y[six]).mean()), acc_none=float((p[~six] == y[~six]).mean()))
        tp = (fl[has] & changed_gt[has]).sum(0); fp = (fl[has] & ~changed_gt[has]).sum(0); fn = (~fl[has] & changed_gt[has]).sum(0)
        pr = tp / np.maximum(tp + fp, 1); rc = tp / np.maximum(tp + fn, 1); f1 = 2 * pr * rc / np.maximum(pr + rc, 1e-9)
        e.update(flag_prec=pr.tolist(), flag_rec=rc.tolist(), flag_f1=f1.tolist(), flag_macro_f1=float(f1.mean()),
                 cm=np.bincount(y[got] * 7 + p[got], minlength=49).reshape(7, 7).tolist())
        beh[f'{win}|{m}'] = e
    res['behaviour'] = beh
    res['main_pred'] = {f'{w}|{m}': v[0].tolist() for (w, m), v in preds.items()}
    # ---- related condition = scenario type (reference) ----------------------------------------------------------
    if conditions:
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler
        classes = sorted(set(name[has])); y = np.array([classes.index(n) if n in classes else -1 for n in name])
        cond = {}
        for win, Ste, okte in (('true', S_true, ok_true), ('pred', S_pred, ok_pred & det)):
            Pc = np.zeros((R, len(classes)), np.float32); got = np.zeros(R, bool)
            for f in range(5):
                tr = has & ok_true & (hf != f); te = has & okte & (hf == f)
                sc = StandardScaler().fit(S_true[tr])
                m = LogisticRegression(C=0.3, max_iter=3000).fit(sc.transform(S_true[tr]), y[tr])
                Pc[np.ix_(te, m.classes_)] = m.predict_proba(sc.transform(Ste[te])); got |= te
            o = np.argsort(-Pc, 1)
            hit = lambda kk: np.array([y[i] in o[i, :kk] for i in np.flatnonzero(has)]) & got[has]
            cond[win] = dict(top1_all=float(hit(1).mean()), top3_all=float(hit(3).mean()), top5_all=float(hit(5).mean()),
                             top1_detected=float(hit(1)[got[has]].mean()), top3_detected=float(hit(3)[got[has]].mean()), n_classes=len(classes))
        res['conditions'] = cond
    if verbose:
        print(f"[k={k} tau={tau:.3f}] detected {res['detected']:.3f} of {res['n_shift']} shift runs | flagged without shift: clean {res['false_clean']:.3f} "
              f"temp-baseline {res['false_temp_baseline']:.3f} temp-only health {res['false_temp_only_health']:.3f}")
        for nm in est:
            o = res[f'onset_{nm}']
            print(f"  onset {nm:8s} median |err| {o['median_abs']:.1f} d, mean {o['mean_abs']:.1f}, bias {o['bias_median']:+.1f}, within 7 d {o['within7']:.3f}, 14 d {o['within14']:.3f}, 30 d {o['within30']:.3f}")
        for kx, e in beh.items():
            print(f"  behaviour {kx:14s} acc all {e['acc_all']:.3f} | detected {e['acc_detected']:.3f} | six-only {e['acc_six']:.3f} none {e['acc_none']:.3f} | flag macro-F1 {e['flag_macro_f1']:.3f}")
        if conditions:
            print('  conditions', {w: {kk: round(v, 3) for kk, v in c.items()} for w, c in res['conditions'].items()})
    return res
