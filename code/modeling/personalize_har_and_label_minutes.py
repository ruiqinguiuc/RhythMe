"""Personalised HAR: fine-tune the cross-home models on one labelled baseline trajectory of the home, then label every
minute of all its trajectories (activity, zone, rest type).

Per home h (cross-home models of h's fold, i.e. trained without h):
  * fine-tune the activity, zone and rest-type models on 40,000 labelled minutes of h's 00_baseline
      -> timelines of all other trajectories of h
  * fine-tune on h's 01_baseline -> timeline of h's 00_baseline
    (so no trajectory is ever labelled by a model that saw its own labels)
  * consistency gate (label-free): a labelled baseline is used for a trajectory only if the two have the same
    sensor-usage profile in their first 28 days (choose_ref); otherwise the other baseline, otherwise the cross-home
    model as it is
  * the cross-home model without fine-tuning is scored on the sampled rows of the home's other trajectories (reference)
  * rest type (nap vs other relaxing): its probability is stored for the minutes predicted `relaxing` (nap_p, 0..255)
    and feeds the daytime-sleep routine features
Outputs: processed_data/har_minute_predictions/<home>__<trajectory>.npz  (act_p, zone_p, nap_p for every minute)
         processed_data/har_scores_per_home/<home>.npz                   (confusion matrices; a home whose file exists is skipped)
usage: python modeling/personalize_har_and_label_minutes.py <worker> <n_workers> [--n 40000 --rounds 40 --zrounds 40 --threads 3]
       worker w of n handles every n-th home, e.g. three processes started with "0 3", "1 3" and "2 3"
"""
import os, sys, time, argparse
import numpy as np
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C, household_folds as D
from data_processing import parse_raw_trajectories as RAW, sensor_minute_features as F, activity_labels as V
from modeling.har_fine_tuning import ft_rows, fit, fit_binary

NAP, RELAX = C.AIDX['nap'], C.AIDX['relaxing']

REL16 = V.A16['relaxing']

ES = dict(pred_early_stop=True, pred_early_stop_freq=10, pred_early_stop_margin=4.0)    # cross-home model alone
ES_BASE = dict(pred_early_stop=True, pred_early_stop_freq=10, pred_early_stop_margin=8.0)


def pred_ft(m, X, n_base):
    """Class of a fine-tuned booster = cross-home trees (the first n_base iterations) + personal trees.
    Prediction early-stop may only be applied to the cross-home part: stopping the whole model early skips the personal
    trees, which sit at the end (measured: 98.6 % instead of 99.86 % on one home). Here the cross-home part stops early
    at margin 8 and the personal trees are always evaluated in full (99.99 % agreement with the exact prediction)."""
    n_all = m.current_iteration()
    raw = m.predict(X, raw_score=True, start_iteration=0, num_iteration=n_base, **ES_BASE)
    if n_all > n_base:
        raw = raw + m.predict(X, raw_score=True, start_iteration=n_base, num_iteration=n_all - n_base)
    return raw.argmax(1)


GATE_TV = 0.05      # largest total-variation distance between two sensor profiles that still counts as the same deployment


def sensor_profile(home, scen, days=C.BASE_DAYS):
    """Label-free signature of a deployment: share of ON events per sensor during the first `days` days."""
    r = RAW.load_raw(home, scen)
    on = (r['ev_v'] == 1) & (r['ev_t'] < r['a_start'][0] + days * 86_400_000)
    c = np.bincount(r['ev_s'][on], minlength=C.MAX_SENSORS).astype(float)
    return c / max(c.sum(), 1)


def choose_ref(scen, prof):
    """Labelled baseline used to personalise the model for `scen`: 00_baseline, else 01_baseline, never the trajectory
    itself, and only if its sensor profile matches the trajectory's (total-variation distance <= GATE_TV).
    None -> no matching labelled baseline: the cross-home model is used as is."""
    for ref in ('00_baseline', '01_baseline'):
        if ref != scen and 0.5 * np.abs(prof[scen] - prof[ref]).sum() <= GATE_TV:
            return ref
    return None


def cm_of(y, p, k):
    ok = y != V.IGN
    return np.bincount(y[ok].astype(np.int64) * k + p[ok], minlength=k * k).reshape(k, k)


def label_minutes(r, b, mp, mzp, mnp, n_act, n_zone, grid=30, edge=1, nap_step=10):
    """Label every minute of one record (raw dict `r`, burst table `b`) with the given activity / zone / rest-type models
    (n_act, n_zone: number of boosting rounds of the cross-home part of the activity / zone model).

    Interval-aware adaptive sampling: within an interval between two bursts the predicted class is piecewise constant, so
    a minute is predicted explicitly only (a) in the first / last `edge`+1 minutes of the interval and on every `grid`-th
    minute, and (b) by bisection between two sampled minutes of the same interval whose activity or zone differ, until
    every change point is pinned to adjacent minutes. Everything else is forward-filled.
    Measured against predicting all minutes: 99.98 % identical labels with 16 % of the rows (the fixed scheme
    "within 20 min of a burst + every 5th minute" needs 61 % for the same agreement)."""
    m0, n = F.minute_grid(r)
    allm = np.arange(n)
    tmid = (m0 + allm) * F.MIN + F.MIN // 2
    k = np.clip(np.searchsorted(b.start, tmid, side='right') - 1, 0, b.n - 1)
    first = np.r_[True, k[1:] != k[:-1]]; last = np.r_[k[1:] != k[:-1], True]
    pos = allm - np.maximum.accumulate(np.where(first, allm, 0))
    rem = np.minimum.accumulate(np.where(last, allm, n)[::-1])[::-1] - allm
    feats = lambda ii: F.burst_minute_features(r, b, ii, K=2, G=5, use_zone=True, use_sens=False)[0]
    pa = np.zeros(n, np.uint8); pz = np.zeros(n, np.uint8); done = np.zeros(n, bool)
    new = np.flatnonzero((pos <= edge) | (rem <= edge) | (pos % grid == 0))
    while len(new):
        X = feats(new)
        pa[new] = pred_ft(mp, X, n_act); pz[new] = pred_ft(mzp, X, n_zone); done[new] = True
        sidx = np.flatnonzero(done); lo, hi = sidx[:-1], sidx[1:]
        split = (k[lo] == k[hi]) & (hi - lo > 1) & ((pa[lo] != pa[hi]) | (pz[lo] != pz[hi]))
        new = (lo[split] + hi[split]) // 2
    fill = np.maximum.accumulate(np.where(done, allm, 0))
    out = dict(act_p=pa[fill], zone_p=pz[fill])
    # rest-type score on relaxing minutes: every sampled minute plus every `nap_step`-th minute of the interval
    nap = np.zeros(n, np.uint8)
    nidx = np.flatnonzero((out['act_p'] == REL16) & (done | (pos % nap_step == 0)))
    if len(nidx):
        nap[nidx] = np.round(255 * mnp.predict(feats(nidx))).astype(np.uint8)
    got = np.zeros(n, bool); got[nidx] = True
    nfill = np.maximum.accumulate(np.where(got | (out['act_p'] != REL16), allm, 0))
    out['nap_p'] = np.where(out['act_p'] == REL16, nap[nfill], 0).astype(np.uint8)
    return out, done


def predict_run(home, scen, mp, mzp, mnp, n_act, n_zone, grid=30, edge=1, nap_step=10):
    """Label every minute of one synthetic trajectory, score it against its labels and store the timeline."""
    r = RAW.load_raw(home, scen)
    out, done = label_minutes(r, F.Bursts(r, home), mp, mzp, mnp, n_act, n_zone, grid, edge, nap_step)
    y, yz = V.minute_labels16(r)
    cms = dict(act_p=cm_of(y, out['act_p'], V.NA), zone_p=cm_of(yz, out['zone_p'], 6))
    y19 = V.minute_labels19(r)[0]; ok = np.isin(y19, [NAP, RELAX])   # rest type, scored on true nap / relaxing minutes
    cms['nap_p'] = np.bincount((y19[ok] == NAP).astype(int) * 2 + (out['nap_p'][ok] > 127), minlength=4).reshape(2, 2)
    np.savez_compressed(f'{C.HAR_PRED}/{home}__{scen}.npz', frac_predicted=np.float32(done.mean()), **out)
    return cms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('worker', type=int); ap.add_argument('n_workers', type=int)
    ap.add_argument('--n', type=int, default=40000)
    ap.add_argument('--rounds', type=int, default=40); ap.add_argument('--zrounds', type=int, default=40)
    ap.add_argument('--threads', type=int, default=3)
    a = ap.parse_args()
    fold_of = D.home_folds(); t0 = time.time()
    for h in C.HOMES[a.worker::a.n_workers]:
        outp = f'{C.HAR_HOME}/{h}.npz'
        if os.path.exists(outp):
            continue
        mfp, mzp, mnpath = C.har_model_paths(fold_of[h])
        mg = lgb.Booster(model_file=mfp, params=dict(num_threads=a.threads))
        mng = lgb.Booster(model_file=mnpath, params=dict(num_threads=a.threads))
        n_zone = lgb.Booster(model_file=mzp).current_iteration()
        res = {}
        models = {}
        for src in ('00_baseline', '01_baseline'):
            X, y, yz, y19 = ft_rows(h, src, a.n)
            Xc = X[:, np.load(f'{C.HAR_ROWS}/{h}__{src}.npz')['zone_cols']]      # room-level feature columns
            okn = np.isin(y19, [NAP, RELAX])
            models[src] = (fit(Xc, y, V.NA, mfp, a.rounds, threads=a.threads), fit(Xc, yz, 6, mzp, a.zrounds, threads=a.threads),
                           fit_binary(Xc[okn], y19[okn] == NAP, mnpath, a.rounds, threads=a.threads))
            if src == '00_baseline':   # scores on the sampled rows of the home's other trajectories
                ev = [np.load(f'{C.HAR_ROWS}/{h}__{s}.npz') for s in C.scenarios(h) if s != '00_baseline']
                Xe = np.concatenate([d['X'] for d in ev]); ye = np.concatenate([d['y'] for d in ev]); yze = np.concatenate([d['yz'] for d in ev])
                Xec = Xe[:, ev[0]['zone_cols']]
                gz = lgb.Booster(model_file=mzp)
                res['samp|act_global'] = cm_of(ye, mg.predict(Xec).argmax(1), V.NA); res['samp|zone_global'] = cm_of(yze, gz.predict(Xec).argmax(1), 6)
                res['samp|act_ft'] = cm_of(ye, models[src][0].predict(Xec).argmax(1), V.NA); res['samp|zone_ft'] = cm_of(yze, models[src][1].predict(Xec).argmax(1), 6)
        prof = {s: sensor_profile(h, s) for s in C.scenarios(h)}
        refs = {}
        for s in C.scenarios(h):
            refs[s] = choose_ref(s, prof)
            mp, mz, mn = models[refs[s]] if refs[s] else (mg, lgb.Booster(model_file=mzp), mng)
            for key, cm in predict_run(h, s, mp, mz, mn, mg.current_iteration(), n_zone).items():
                res[f'{s}|{key}'] = cm
        res['refs'] = np.array([f'{k}={v}' for k, v in refs.items()])
        np.savez_compressed(outp, **res)
        full = sum(v for k, v in res.items() if k.endswith('|act_p') and k[:2].isdigit()); fg = res['samp|act_global']
        if any(v != ('01_baseline' if k == '00_baseline' else '00_baseline') for k, v in refs.items()):
            print('  non-default references:', {k: v for k, v in refs.items() if v != ('01_baseline' if k == '00_baseline' else '00_baseline')}, flush=True)
        print(h, f'{round(time.time() - t0)}s  act16 personalised (all minutes) {V.cm_scores(full)["top1"]:.2f} | sampled rows: fine-tuned {V.cm_scores(res["samp|act_ft"])["top1"]:.2f} cross-home {V.cm_scores(fg)["top1"]:.2f}', flush=True)
    print('WORKER_DONE', flush=True)


if __name__ == '__main__':
    main()
