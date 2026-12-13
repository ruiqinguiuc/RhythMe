"""Train the main day-state model on the 1,000 synthetic trajectories (28-day personal baseline) and evaluate the
whole chain on held-out homes: day state, detection of persistent shifts, onset, behaviour change.

Per source of the daily features (har = HAR timeline, the reported setting; oracle = ground-truth timeline, a reference):
    processed_data/day_state_probabilities/<source>_main_model.npy   out-of-fold day-state probabilities
    trained_models/day_state_<source>_fold<f>.txt                    the five fold models (they also score the real homes)
    processed_data/cohort_normalization_<source>.npz                 cohort statistics of the normalisation, for the same purpose
    processed_data/detected_onsets_<source>.npz                      estimated and true onset day of every trajectory
    results/routine_shift_<source>.json                              all figures, also split into original 700 / added 300
In the result file `day_*` is the day-state classification ("Outcome 1") and `o2` the trajectory-level results ("Outcome 2").
usage: python modeling/train_day_state_model_and_detect_shifts.py --source har|oracle [--threads 6]
"""
import os, sys, json, time, argparse, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C
from modeling import (personal_baseline_normalization as SD, daily_feature_dataset as VD, day_state_model as S,
                      shift_onset_and_behaviour as O)
warnings.filterwarnings('ignore')

K = 7      # persistence: days in a row above the threshold


def onset_stats(err):
    err = np.asarray(err, float); err = err[~np.isnan(err)]
    if not len(err):
        return dict(n=0)
    return dict(n=int(len(err)), median_abs=float(np.median(np.abs(err))), bias_median=float(np.median(err)),
                within7=float((np.abs(err) <= 7).mean()), within14=float((np.abs(err) <= 14).mean()),
                within30=float((np.abs(err) <= 30).mean()), late30=float((err > 30).mean()), early30=float((err < -30).mean()))


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--source', default='har'); ap.add_argument('--threads', type=int, default=6)
    a = ap.parse_args()
    S.LGB_P['num_threads'] = a.threads
    src = a.source; t0 = time.time()
    d = S.prep([src])
    # cohort statistics of the personal-baseline normalisation (same call as in S.prep)
    X, names, lab, ss, st, valid, meta, Bg = VD.load_all((src,))
    stats = {}; SD.normalise(X, valid, B=d['base'], stats=stats)
    np.savez(f'{C.PROCESSED}/cohort_normalization_{src}.npz', names=np.array(names), **stats); del X
    P = S.run_model('retrospective', d, save_as=src, **S.MAIN)
    np.save(f'{C.PROB}/{src}_main_model.npy', P.astype(np.float16))
    print(f'day-state model [{src}] trained in {round(time.time() - t0)} s', flush=True)

    use, kind, batch, name = d['use'], meta['kind'], meta['batch'], meta['name']
    pred = P.argmax(2)
    res = dict(source=src, base=d['base'], n_runs=len(lab), n_days=int(use.sum()), params=dict(rounds=S.MAIN['rounds'], leaves=S.MAIN['params']['num_leaves']))
    # ---- day state (Outcome 1) ---------------------------------------------------------------------------------
    res['day_all'] = S.day_metrics(pred, lab, use)
    for b, nm in ((0, 'original'), (1, 'added')):
        res[f'day_{nm}'] = S.day_metrics(pred[batch == b], lab[batch == b], use[batch == b])
    hf = d['hf']
    res['day_acc_fold'] = [float((pred[hf == f][use[hf == f]] == lab[hf == f][use[hf == f]]).mean()) for f in range(5)]
    home = meta['home']
    res['day_acc_home'] = {C.HOMES[h]: float((pred[home == h][use[home == h]] == lab[home == h][use[home == h]]).mean()) for h in np.unique(home)}
    res['day_acc_kind'] = {k: float((pred[kind == k][use[kind == k]] == lab[kind == k][use[kind == k]]).mean()) for k in np.unique(kind)}
    # temporary days by the length of their episode (added trajectories: 2-10 days; original: includes months-long ones)
    ep = np.zeros(lab.shape, np.int32)
    for i in range(len(lab)):
        t = (lab[i] == 2).astype(np.int8); dd = np.diff(np.r_[0, t, 0]); s_, e_ = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
        for x, y in zip(s_, e_):
            ep[i, x:y] = y - x
    tm = use & (lab == 2)
    res['temp_recall_by_episode_len'] = {f'{lo}-{hi}': dict(n=int((tm & (ep >= lo) & (ep <= hi)).sum()),
                                                            recall=float((pred[tm & (ep >= lo) & (ep <= hi)] == 2).mean()),
                                                            as_shift=float((pred[tm & (ep >= lo) & (ep <= hi)] == 1).mean()))
                                         for lo, hi in ((1, 3), (4, 7), (8, 14), (15, 30), (31, 400)) if (tm & (ep >= lo) & (ep <= hi)).any()}
    # ---- detection, onset, behaviour (Outcome 2) ---------------------------------------------------------------------------------
    o = O.run(d, P, k=K, methods=('proxy', 'hybrid2'), verbose=True)
    seg, tau, above = O.detect(P, d, K)
    has = (lab == 1).any(1); det = seg >= 0; onset = np.where(has, (lab == 1).argmax(1), -1)
    err = np.where(has & det, seg - onset, np.nan)
    res['o2'] = dict(k=K, tau=float(tau), n_shift=int(has.sum()), detected=float(det[has].mean()),
                     detected_original=float(det[has & (batch == 0)].mean()), n_shift_original=int((has & (batch == 0)).sum()),
                     detected_added=float(det[has & (batch == 1)].mean()), n_shift_added=int((has & (batch == 1)).sum()),
                     flagged_baseline=float(det[np.isin(kind, ['baseline_clean', 'baseline_temp'])].mean()),
                     flagged_clean=float(det[kind == 'baseline_clean'].mean()), flagged_temp_baseline=float(det[kind == 'baseline_temp'].mean()),
                     flagged_temp_only=float(det[~has & (kind == 'health')].mean()), n_temp_only=int((~has & (kind == 'health')).sum()),
                     onset_all=onset_stats(err), onset_original=onset_stats(err[batch == 0]), onset_added=onset_stats(err[batch == 1]),
                     behaviour={k_: dict(acc_detected=v['acc_detected'], acc_all=v['acc_all'], acc_six=v['acc_six'], acc_none=v['acc_none'], n=v['n_detected'])
                                for k_, v in o['behaviour'].items()},
                     conditions=o.get('conditions'))
    # an estimated onset that falls in a short disturbance before the true onset (added trajectories)
    early = has & det & (seg < onset - 7)
    res['o2']['early_onset_in_temp'] = dict(n_early=int(early.sum()), in_temporary=int(sum(lab[i, seg[i]] == 2 for i in np.flatnonzero(early))))
    scen = {}
    for n in sorted(set(name[has])):
        m = has & (name == n)
        scen[n] = dict(n=int(m.sum()), detected=float(det[m].mean()), shift_recall=float((pred[m][use[m] & (lab[m] == 1)] == 1).mean()))
    res['o2']['by_scenario'] = scen
    json.dump(res, open(f'{C.RESULTS}/routine_shift_{src}.json', 'w'), indent=1)
    np.savez(f'{C.PROCESSED}/detected_onsets_{src}.npz', seg=seg, onset=onset, tau=tau, det=det)
    m = res['day_all']
    print(f"[{src}] days {res['n_days']}  acc {m['acc']:.4f}  macro-F1 {m['macro_f1']:.4f}  recall N {m['rec_normal']:.3f} S {m['rec_shift']:.3f} T {m['rec_temporary']:.3f}"
          f"  | original acc {res['day_original']['acc']:.4f}  added acc {res['day_added']['acc']:.4f} (T recall {res['day_added']['rec_temporary']:.3f})")
    print(f"[{src}] detected {res['o2']['detected']:.3f} of {res['o2']['n_shift']} (original {res['o2']['detected_original']:.3f}, added {res['o2']['detected_added']:.3f})"
          f"  baselines flagged {res['o2']['flagged_baseline']:.3f}  temporary-only flagged {res['o2']['flagged_temp_only']:.3f}  tau {tau:.3f}")
    print(f"[{src}] onset", res['o2']['onset_all'])
    print('temporary recall by episode length', res['temp_recall_by_episode_len'])
    print('total', round(time.time() - t0), 's')
