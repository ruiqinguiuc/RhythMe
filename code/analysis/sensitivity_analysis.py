"""Sensitivity analyses on the 1,000 synthetic trajectories (daily features from the HAR timeline, main day-state model).

baseline_length : personal baseline of 7 / 14 / 28 / 42 days. The day-state model is retrained for 7, 14 and 42 (28 is
                  the main model). Every variant is scored twice: on the days after its own baseline, and on the same
                  days for all (day >= 42, the longest baseline).
persistence     : persistence threshold k = 3 / 7 / 14 / 28 days, no retraining. Main (retrospective) model: detection,
                  false flags, onset error, with the threshold recalibrated for every k (5 % of the baselines flagged)
                  and with the threshold of the main setting kept. Causal model (trailing windows only): alarm delay.
shift_magnitude : shift trajectories split into thirds by the size of the true change (mild / moderate / severe), and
                  shift days by the progress of a gradual change (s_shift).
-> results/sensitivity_<mode>.json
usage: python analysis/sensitivity_analysis.py baseline_length|persistence|shift_magnitude [--threads 8]
"""
import os, sys, json, time, argparse, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C
from modeling import (personal_baseline_normalization as SD, daily_feature_dataset as VD, day_state_model as S,
                      shift_onset_and_behaviour as O)
warnings.filterwarnings('ignore')

K = 7
BASES = (7, 14, 28, 42)
KS = (3, 7, 14, 28)
r3 = lambda e, keys: {x: round(float(e[x]), 3) for x in keys if x in e}


def chain(d, P, k=K, fa=0.05, theta=VD.THETA, tau=None, cond=False, methods=('proxy', 'hybrid2')):
    """Day-state metrics and the trajectory-level results (detection, onset, behaviour) for one set of probabilities."""
    m = S.summarise(P, d)
    r = O.run(d, P, k=k, theta=theta, methods=methods, verbose=False, conditions=cond, fa=fa, tau=tau)
    o = r['onset_segment']
    out = dict(acc=m['acc'], macro_f1=m['macro_f1'], rec_normal=m['rec_normal'], rec_shift=m['rec_shift'], rec_temporary=m['rec_temporary'],
               prec_normal=m['prec_normal'], prec_shift=m['prec_shift'], prec_temporary=m['prec_temporary'],
               tau=r['tau'], detected=r['detected'], false_clean=r['false_clean'], false_temp_baseline=r['false_temp_baseline'],
               false_temp_only=r['false_temp_only_health'], false_noshift=r['false_all_noshift'],
               onset_median=o['median_abs'], onset_mean=o['mean_abs'], onset_within7=o['within7'], onset_within14=o['within14'], onset_bias=o['bias_median'])
    for mth in methods:
        b = r['behaviour'][f'pred|{mth}']
        out[f'beh_{mth}_all'] = b['acc_all']; out[f'beh_{mth}_detected'] = b['acc_detected']; out[f'beh_{mth}_flagF1'] = b['flag_macro_f1']
        out[f'beh_{mth}_truewin'] = r['behaviour'][f'true|{mth}']['acc_all']
    if cond:
        out['cond_top1'] = r['conditions']['pred']['top1_all']; out['cond_top3'] = r['conditions']['pred']['top3_all']
        out['cond_top1_detected'] = r['conditions']['pred']['top1_detected']; out['cond_top3_detected'] = r['conditions']['pred']['top3_detected']
    return out


def causal_alarm(d, P, k, fa=0.05):
    """Online view: alarm when P(shift) > tau on k consecutive days; delay = alarm day - true onset."""
    lab = d['lab']; has = (lab == 1).any(1); onset = np.where(has, (lab == 1).argmax(1), -1)
    use = d['use']; kind = d['meta']['kind']
    s = np.where(use, P[:, :, 1], -np.inf); pm = s.copy()
    for j in range(1, k):
        pm[:, j:] = np.minimum(pm[:, j:], s[:, :-j])
    pm[:, :d['base'] + k - 1] = -np.inf
    base = np.isin(kind, ['baseline_clean', 'baseline_temp'])
    tau = float(np.quantile(pm[base].max(1), 1 - fa))
    day = np.arange(lab.shape[1])[None, :]
    post = (pm > tau) & (day >= onset[:, None])
    first = np.where(post.any(1), post.argmax(1), 10 ** 6)
    det = has & post.any(1); delay = (first - onset)[det]
    return dict(tau=tau, detected=float(det.sum() / has.sum()), delay_median=float(np.median(delay)), det_within14=float(((first - onset)[has] <= 14).mean()),
                det_within30=float(((first - onset)[has] <= 30).mean()), det_within60=float(((first - onset)[has] <= 60).mean()),
                false_temp_only=float(((pm > tau).any(1) & ~has & ~base).sum() / max((~has & ~base).sum(), 1)),
                false_pre_onset=float((has & ((pm > tau) & (day < onset[:, None])).any(1)).sum() / has.sum()))


def main_prob():
    return np.load(f'{C.PROB}/har_main_model.npy').astype(np.float32)


def causal_prob(d, kw_c):
    """Out-of-fold probabilities of the causal model: trained once, then read from processed_data. The stored (16-bit)
    values are returned in both cases, so that a re-run gives the same numbers."""
    p = f'{C.PROB}/har_causal_model.npy'
    if not os.path.exists(p):
        np.save(p, S.run_model('causal', d, **kw_c).astype(np.float16))
    return np.load(p).astype(np.float32)


def alarm_delay(d, P, k, tau):
    """Days from the true onset to the day on which k consecutive days above tau are complete (alarms from the onset on)."""
    lab, use = d['lab'], d['use']; has = (lab == 1).any(1); onset = np.where(has, (lab == 1).argmax(1), -1)
    s = np.where(use, P[:, :, 1], -np.inf); pm = s.copy()
    for j in range(1, k):
        pm[:, j:] = np.minimum(pm[:, j:], s[:, :-j])
    pm[:, :d['base'] + k - 1] = -np.inf
    post = (pm > tau) & (np.arange(lab.shape[1])[None, :] >= onset[:, None])
    return np.where(has & post.any(1), post.argmax(1) - onset, np.nan)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode'); ap.add_argument('--threads', type=int, default=8)
    a = ap.parse_args()
    assert a.mode in ('baseline_length', 'persistence', 'shift_magnitude'), a.mode
    S.LGB_P['num_threads'] = a.threads
    kw = dict(S.MAIN, verbose=False)
    out = f'{C.RESULTS}/sensitivity_{a.mode}.json'; res = json.load(open(out)) if os.path.exists(out) else {}
    t0 = time.time()
    d28 = S.prep(['har']); T = d28['lab'].shape[1]

    if a.mode == 'baseline_length':
        common = d28['valid'] & (np.arange(T)[None, :] >= max(BASES))
        for Bn in BASES:
            d = d28 if Bn == C.BASE_DAYS else S.prep(['har'], base=Bn)
            pp = f'{C.PROB}/har_main_model.npy' if Bn == C.BASE_DAYS else f'{C.PROB}/har_baseline_{Bn}_days.npy'
            if not os.path.exists(pp):
                np.save(pp, S.run_model('retrospective', d, **kw).astype(np.float16))
            P = np.load(pp).astype(np.float32)          # the stored (16-bit) values, so that a re-run gives the same numbers
            res[str(Bn)] = dict(own_days=chain(d, P), common_days=chain(dict(d, use=common, base=max(BASES)), P),
                                n_days_own=int(d['use'].sum()), n_days_common=int(common.sum()))
            json.dump(res, open(out, 'w'), indent=1)
            for nm in ('own_days', 'common_days'):
                print(f'B {Bn:2d} {nm:12s}', r3(res[str(Bn)][nm], ('acc', 'macro_f1', 'rec_normal', 'rec_shift', 'rec_temporary', 'tau', 'detected', 'false_temp_only',
                                                                'onset_median', 'onset_within7', 'beh_hybrid2_detected')), round(time.time() - t0), 's', flush=True)

    elif a.mode == 'persistence':
        P = main_prob(); tau_main = json.load(open(f'{C.RESULTS}/routine_shift_har.json'))['o2']['tau']
        Pc = causal_prob(d28, dict(rounds=300, verbose=False))
        res['causal_day'] = {x: v for x, v in S.summarise(Pc, d28).items() if x != 'cm'}
        print('causal model, days:', r3(res['causal_day'], ('acc', 'macro_f1', 'rec_normal', 'rec_shift', 'rec_temporary')), round(time.time() - t0), 's', flush=True)
        for k in KS:
            e = chain(d28, P, k=k); f = chain(d28, P, k=k, tau=tau_main)
            dl = alarm_delay(d28, P, k, e['tau']); has = (d28['lab'] == 1).any(1)
            e.update(day_acc_min_duration=S.summarise(P, d28, k)['acc'], day_f1_min_duration=S.summarise(P, d28, k)['macro_f1'],
                     hindsight_delay_median=float(np.nanmedian(dl)), fixed_tau={x: f[x] for x in ('tau', 'detected', 'false_clean', 'false_temp_baseline', 'false_temp_only',
                                                                                              'false_noshift', 'onset_median', 'onset_within7')})
            c = causal_alarm(d28, Pc, k)
            res[str(k)] = dict(retrospective=e, causal=c)
            json.dump(res, open(out, 'w'), indent=1)
            print(f'k {k:2d} retrospective', r3(e, ('tau', 'detected', 'false_noshift', 'false_temp_only', 'onset_median', 'onset_within7', 'beh_hybrid2_detected',
                                                   'day_acc_min_duration')), '| threshold kept:', r3(e['fixed_tau'], ('detected', 'false_noshift', 'false_temp_only', 'onset_median')), flush=True)
            print(f'k {k:2d} causal       ', r3(c, ('tau', 'detected', 'delay_median', 'det_within14', 'det_within30', 'det_within60', 'false_temp_only', 'false_pre_onset')),
                  round(time.time() - t0), 's', flush=True)

    elif a.mode == 'shift_magnitude':
        P = main_prob(); lab, use, valid, meta = d28['lab'], d28['use'], d28['valid'], d28['meta']
        has = (lab == 1).any(1); onset = np.where(has, (lab == 1).argmax(1), -1)
        # size of the true change: ground-truth timeline, mean z over the true shift days, mean of the 5 largest |.| (baseline SDs)
        Xo, _, _, ss, _, valid_o, _, _ = VD.load_all(('oracle',))
        Zo, _, _ = SD.normalise(Xo, valid_o, B=C.BASE_DAYS); del Xo
        mag = np.full(len(lab), np.nan); rms = mag.copy()
        for i in np.flatnonzero(has):
            m = Zo[i, (lab[i] == 1) & valid_o[i]].mean(0)
            mag[i] = np.sort(np.abs(m))[-5:].mean(); rms[i] = np.sqrt((m ** 2).mean())
        # the same statistic on the trajectories without a persistent shift (days after day 120): the noise floor
        floor = [np.sort(np.abs(Zo[i, valid_o[i] & (np.arange(T) >= 120) & (lab[i] == 0)].mean(0)))[-5:].mean() for i in np.flatnonzero(~has)
                 if (valid_o[i] & (np.arange(T) >= 120) & (lab[i] == 0)).sum() >= 28]
        q = np.quantile(mag[has], [1 / 3, 2 / 3]); level = np.where(has, np.digitize(mag, q), -1)
        seg, tau, _ = O.detect(P, d28, K); det = seg >= 0; err = np.where(has & det, seg - onset, np.nan)
        pred = P.argmax(2); Pc = causal_prob(d28, dict(rounds=300, verbose=False))
        tau_c = causal_alarm(d28, Pc, K)['tau']; dl = alarm_delay(d28, Pc, K, tau_c)
        from scipy.stats import spearmanr
        res = dict(definition='mean of the 5 largest |mean z| over the true shift days, ground-truth timeline, baseline SDs', cut=q.tolist(),
                   noise_floor_median=float(np.median(floor)), spearman_top5_vs_rms=float(spearmanr(mag[has], rms[has])[0]), tau=float(tau), levels={})
        for l, nm in enumerate(('mild', 'moderate', 'severe')):
            m = level == l; sd = use[m] & (lab[m] == 1); e = err[m]; e = e[~np.isnan(e)]; dd = dl[m]
            names, cnt = np.unique(meta['name'][m], return_counts=True); o = np.argsort(-cnt)[:6]
            res['levels'][nm] = dict(n=int(m.sum()), magnitude_range=[float(mag[m].min()), float(mag[m].max())], magnitude_median=float(np.median(mag[m])),
                                     n_original=int((m & (meta['batch'] == 0)).sum()), n_added=int((m & (meta['batch'] == 1)).sum()),
                                     detected=float(det[m].mean()), shift_day_recall=float((pred[m][sd] == 1).mean()), p_shift_mean=float(P[m][sd][:, 1].mean()),
                                     onset_median=float(np.median(np.abs(e))), onset_within7=float((np.abs(e) <= 7).mean()), onset_within14=float((np.abs(e) <= 14).mean()),
                                     causal_detected=float((~np.isnan(dd)).mean()), causal_delay_median=float(np.nanmedian(dd)),
                                     causal_within30=float((np.nan_to_num(dd, nan=1e6) <= 30).mean()),
                                     scenarios={str(names[j]): int(cnt[j]) for j in o})
            print(f'{nm:9s}', {x: (round(v, 3) if isinstance(v, float) else v) for x, v in res['levels'][nm].items() if x != 'scenarios'}, flush=True)
            print('          most common scenarios:', res['levels'][nm]['scenarios'])
        dq = np.quantile(mag[has], np.linspace(0, 1, 11)); dl_ = np.clip(np.digitize(mag, dq[1:-1]), 0, 9)
        res['deciles'] = [dict(lo=float(dq[j]), hi=float(dq[j + 1]), n=int((has & (dl_ == j)).sum()), detected=float(det[has & (dl_ == j)].mean()),
                               causal_detected=float((~np.isnan(dl[has & (dl_ == j)])).mean())) for j in range(10)]
        print('deciles:', [(round(x['lo'], 2), round(x['hi'], 2), round(x['detected'], 2)) for x in res['deciles']])
        res['onset_day_min'] = int(onset[has].min()); res['noise_floor_q'] = np.quantile(floor, [0.25, 0.5, 0.75, 0.95]).tolist()
        print('earliest true onset day', res['onset_day_min'], '| noise floor quartiles and 95 %', np.round(res['noise_floor_q'], 2), 'n', len(floor))
        # gradual changes: shift days by the progress of the change (s_shift, 1 = full effect)
        res['progress'] = {}
        sd = use & (lab == 1)
        for lo, hi, nm in ((0, 1 / 3, 'up to 1/3 of the full change'), (1 / 3, 2 / 3, '1/3 to 2/3'), (2 / 3, 0.999, '2/3 to full'), (0.999, 9, 'full change')):
            m = sd & (ss > lo) & (ss <= hi)
            res['progress'][nm] = dict(n=int(m.sum()), runs=int(m.any(1).sum()), recall=float((pred[m] == 1).mean()), as_normal=float((pred[m] == 0).mean()),
                                       p_shift_mean=float(P[..., 1][m].mean()))
            print(f'progress {nm:30s}', {x: (round(v, 3) if isinstance(v, float) else v) for x, v in res['progress'][nm].items()}, flush=True)
        print('cut points', np.round(q, 2), 'noise floor (trajectories without a shift)', round(res['noise_floor_median'], 2), 'Spearman top-5 vs RMS', round(res['spearman_top5_vs_rms'], 3))
        json.dump(res, open(out, 'w'), indent=1)
    print('done', round(time.time() - t0), 's')
