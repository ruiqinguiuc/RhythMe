"""Which daily features drive the "persistent shift" output of the main day-state model (HAR timeline).

For a sample of scored days of the held-out homes, TreeSHAP (LightGBM pred_contrib) gives the contribution of every model
input to the shift-class score. The model inputs are per daily feature (10 window summaries + 2 whole-record means) or
cross-feature summaries (magnitudes "how unusual", offline change-point). The contribution of a cross-feature summary
is passed on to the daily features in proportion to their share of that summary on that day:
    mean of the 5 largest |m_j|  ->  |m_j| / sum over those 5
    RMS of m                     ->  m_j^2 / sum_j m_j^2
    change-point distance / gain ->  squared mean difference of feature j across the change-point / sum over features
Importance of a daily feature = mean |contribution| over the sampled days; a dimension = sum over its features.
The five dimensions (Timing, Duration, Frequency, Transition, Spatial pattern) and the English label of every daily
feature are defined in `describe`.
-> results/feature_importance.json
With --occlude: check on the detection itself - the features of one dimension are held at the personal baseline
(z = 0), or only that dimension is kept, and the detection is repeated without retraining
-> results/feature_importance_occlusion.json
usage: python analysis/feature_importance.py [--step 5] [--occlude] [--threads 8]
"""
import os, sys, json, time, argparse
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C
from modeling import day_state_model as S

DIMS = ['Timing', 'Duration', 'Frequency', 'Transition', 'Spatial pattern']
PART = dict(night='night, 22–06', morn='morning, 06–12', aft='afternoon, 12–18', eve='evening, 18–22')
ACT = dict(sleep='Sleep', relaxing='Relaxing', working='Working', breakfast='Breakfast', lunch='Lunch', dinner='Dinner',
           snack_or_drink='Snack / drink', doing_chores='Chores', taking_medication='Medication', toileting='Toileting',
           bed_to_toilet='Bed-to-toilet', personal_hygiene='Personal hygiene', dressing_grooming='Dressing / grooming',
           entering_or_leaving_home='Entering / leaving home', leaving_home='Leaving-home', out_of_home='Out-of-home')
ZONE = dict(bathroom='Bathroom', bedroom='Bedroom', kitchen_dining='Kitchen / dining', living_work='Living / work area',
            transition='Transition-zone', outside_home='Outside-home')
FIXED = {
    'min_dining_total': ('Duration', 'Meal duration, all meals'), 'min_toilet_total': ('Duration', 'Toileting duration, total'),
    'min_home_active': ('Duration', 'Active-at-home duration'), 'n_meals_total': ('Frequency', 'Eating occasions per day'),
    'n_toilet_total': ('Frequency', 'Toilet visits per day'), 'n_out_of_home': ('Frequency', 'Outings per day'),
    'n_switches': ('Transition', 'Activity switches per day'), 'n_zone_changes': ('Transition', 'Zone changes per day'),
    'sleep_daytime': ('Duration', 'Sleep duration, 10–20'), 'rest_or_sleep_daytime': ('Duration', 'Rest or sleep duration, 10–20'),
    'longest_rest_bout_daytime': ('Duration', 'Longest daytime rest bout'), 'mean_rest_bout_daytime': ('Duration', 'Mean daytime rest bout'),
    'rest_bedroom_daytime': ('Spatial pattern', 'Daytime rest in the bedroom'), 'rest_living_daytime': ('Spatial pattern', 'Daytime rest in the living area'),
    'nap_min': ('Duration', 'Estimated nap duration'), 'nap_min_daytime': ('Duration', 'Estimated nap duration, 10–20'),
    'nap_hard_min': ('Duration', 'Confident nap duration'), 'nap_n': ('Frequency', 'Nap bouts per day'),
    'nap_plus_daytime_sleep': ('Duration', 'Nap + daytime sleep duration'),
    'n_bathroom_visits': ('Spatial pattern', 'Bathroom visits per day'), 'n_kitchen_visits': ('Spatial pattern', 'Kitchen visits per day'),
    'bedroom_daytime': ('Spatial pattern', 'Bedroom occupancy outside the night'),
    't_wake': ('Timing', 'Wake-up time'), 't_bed': ('Timing', 'Bedtime'), 'main_sleep_len': ('Duration', 'Main night sleep duration'),
    'main_sleep_interruptions': ('Frequency', 'Night sleep interruptions'), 'longest_sleep_run': ('Duration', 'Longest uninterrupted sleep'),
    't_first_meal': ('Timing', 'First meal time'), 't_last_meal': ('Timing', 'Last meal time'), 't_first_out': ('Timing', 'First outing time'),
    't_last_out': ('Timing', 'Last time out of home'), 't_first_med': ('Timing', 'First medication time'), 't_first_hygiene': ('Timing', 'First hygiene time'),
}
PARTED = dict(sleep=('Duration', 'Sleep duration'), rest=('Duration', 'Rest duration'), active=('Duration', 'Active-at-home duration'), out=('Duration', 'Out-of-home duration'),
              ntoilet=('Frequency', 'Toilet visits'), nswitch=('Transition', 'Activity switches'), nmeal=('Frequency', 'Eating occasions'), nout=('Frequency', 'Outings'))


def describe(name):
    """(dimension, English label) of a daily feature."""
    n = name.split(':', 1)[1]
    if n in FIXED:
        return FIXED[n]
    if n.startswith('zmin_'):
        return 'Spatial pattern', f'{ZONE[n[5:]]} occupancy duration'
    if n.startswith('min_rest_bouts_ge'):
        return 'Duration', f'Daytime rest in bouts >= {n.split("ge")[1].split("_")[0]} min'
    if n.startswith('n_rest_bouts_ge'):
        return 'Frequency', f'Daytime rest bouts >= {n.split("ge")[1].split("_")[0]} min'
    if n.startswith('nap_') and n[4:] in PART:
        return 'Duration', f'Estimated nap duration ({PART[n[4:]]})'
    head, _, tail = n.rpartition('_')
    if tail in PART and head in PARTED:
        return PARTED[head][0], f'{PARTED[head][1]} ({PART[tail]})'
    if n.startswith('min_'):
        return 'Duration', f'{ACT[n[4:]]} duration'
    if n.startswith('n_'):
        return 'Frequency', f'{ACT[n[2:]]} bouts per day'
    raise KeyError(name)


def cp_shares(Z, valid, min_seg=14):
    """Share of every feature in the gain of the offline single change-point (rolling_stats_and_changepoint.binseg_single)."""
    R, T, F = Z.shape; out = np.full((R, F), 1.0 / F, np.float32)
    for i in range(R):
        z = Z[i, valid[i]]; n = len(z); c = np.cumsum(z, 0)
        k = np.arange(min_seg, n - min_seg)
        d2 = (c[k - 1] / k[:, None] - (c[-1] - c[k - 1]) / (n - k)[:, None]) ** 2
        j = (d2.mean(1) * k * (n - k) / n).argmax()
        if d2[j].sum() > 0:
            out[i] = d2[j] / d2[j].sum()
    return out


def top5_share(m):
    a = np.abs(m); idx = np.argsort(a, 1)[:, -5:]; w = np.zeros_like(a)
    np.put_along_axis(w, idx, np.take_along_axis(a, idx, 1), 1)
    s = w.sum(1, keepdims=True)
    return np.where(s > 0, w / np.maximum(s, 1e-12), 1.0 / m.shape[1])


def rms_share(m):
    w = m.astype(np.float64) ** 2; s = w.sum(1, keepdims=True)
    return np.where(s > 0, w / np.maximum(s, 1e-12), 1.0 / m.shape[1])


def attribute(c, X, cps, F):
    """c: SHAP of the shift score per model input [n, 12F + 33]; X: the inputs; cps: change-point shares [n, F].
    -> per daily feature: direct part, part passed on from the magnitude summaries, part from the change-point."""
    b = [X[:, i * F:(i + 1) * F] for i in range(10)]; a = 10 * F
    direct = sum(c[:, i * F:(i + 1) * F] for i in range(10)) + c[:, a + 26:a + 26 + F] + c[:, a + 26 + F:a + 26 + 2 * F]
    mags = [b[0], b[1], b[3], b[4], b[0] - b[4], b[5], b[7], b[8], b[9], b[0] - b[8], b[9] - b[4], b[9] - b[8], b[8] - b[4]]
    mag = np.zeros_like(direct)
    for i, m in enumerate(mags):
        mag += c[:, a + i, None] * top5_share(m) + c[:, a + 13 + i, None] * rms_share(m)
    ep, ef = X[:, a + 26:a + 26 + F], X[:, a + 26 + F:a + 26 + 2 * F]; q = a + 26 + 2 * F
    for i, (m, fn) in enumerate(((ep, top5_share), (ef, top5_share), (ef - ep, top5_share), (ef, rms_share), (ef - ep, rms_share))):
        mag += c[:, q + i, None] * fn(m)
    cp = (c[:, q + 5] + c[:, q + 6])[:, None] * cps
    return direct, mag, cp


def occlusion(d, dim, threads):
    """Check on the detection itself: hold the features of one dimension at the personal baseline (z = 0) on every day,
    or keep only that dimension, rebuild the model inputs and re-run the detection rule with the main threshold."""
    import lightgbm as lgb
    from modeling import shift_onset_and_behaviour as O
    Z, lab, use, hf, kind = d['Z'], d['lab'], d['use'], d['hf'], d['meta']['kind']
    R, T, F = Z.shape; tau = json.load(open(f'{C.RESULTS}/routine_shift_har.json'))['o2']['tau']
    models = [lgb.Booster(model_file=C.day_state_model_path('har', f)) for f in range(5)]
    has = (lab == 1).any(1); basel = np.isin(kind, ['baseline_clean', 'baseline_temp']); sd = use & (lab == 1)
    variants = [('all features', np.ones(F, bool))] + [(f'without {D}', dim != k) for k, D in enumerate(DIMS)] + [(f'only {D}', dim == k) for k, D in enumerate(DIMS)]
    out = {}; t0 = time.time()
    for name, keep in variants:
        P = np.zeros((R, T, 3), np.float32); Zv = Z * keep[None, None, :].astype(np.float32)
        for f in range(5):
            te = hf == f
            Fw = np.concatenate([S.win_feats(Zv[te], 'bi', 28, True), S.ctx_feats(Zv[te], d['valid'][te])], 2)
            P[te] = models[f].predict(Fw.reshape(-1, Fw.shape[2]), num_threads=threads).reshape(te.sum(), T, 3)
        seg, _, _ = O.detect(P, d, 7, tau=tau); det = seg >= 0
        out[name] = dict(detected=float(det[has].mean()), flagged_baseline=float(det[basel].mean()), p_shift_on_shift_days=float(P[..., 1][sd].mean()),
                         shift_recall=float((P.argmax(2)[sd] == 1).mean()), day_acc=float((P.argmax(2)[use] == lab[use]).mean()))
        print(f'{name:26s}', {k: round(v, 3) for k, v in out[name].items()}, round(time.time() - t0), 's', flush=True)
    return dict(tau=tau, variants=out)


if __name__ == '__main__':
    import lightgbm as lgb
    ap = argparse.ArgumentParser(); ap.add_argument('--step', type=int, default=5); ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--occlude', action='store_true')
    a = ap.parse_args()
    t0 = time.time()
    d = S.prep(['har']); names = d['names']; F = len(names)
    dim = np.array([DIMS.index(describe(n)[0]) for n in names]); label = [describe(n)[1] for n in names]
    assert len(set(label)) == F
    if a.occlude:
        json.dump(occlusion(d, dim, a.threads), open(f'{C.RESULTS}/feature_importance_occlusion.json', 'w'), indent=1)
        sys.exit()
    acc = {k: np.zeros(F) for k in ('all', 'shift_days', 'direct', 'mag', 'cp')}; n_all = n_shift = 0
    raw = dict(per_feature=0.0, magnitude=0.0, change_point=0.0)          # mean |SHAP| by kind of model input, before passing on
    for f in range(5):
        te = np.flatnonzero(d['hf'] == f)
        Z, valid, use, lab = d['Z'][te], d['valid'][te], d['use'][te], d['lab'][te]
        Fw = np.concatenate([S.win_feats(Z, 'bi', 28, True), S.ctx_feats(Z, valid)], 2)
        ri, ti = np.nonzero(use); sel = np.arange(f % a.step, len(ri), a.step); ri, ti = ri[sel], ti[sel]
        X = Fw[ri, ti]; del Fw
        m = lgb.Booster(model_file=C.day_state_model_path('har', f), params=dict(num_threads=a.threads))
        c = m.predict(X, pred_contrib=True).reshape(len(X), 3, -1)[:, 1, :-1]
        direct, mag, cp = attribute(c, X, cp_shares(Z, valid)[ri], F)
        A = np.abs(direct + mag + cp); sh = lab[ri, ti] == 1
        acc['all'] += A.sum(0); acc['shift_days'] += A[sh].sum(0); n_all += len(A); n_shift += int(sh.sum())
        for k, v in (('direct', direct), ('mag', mag), ('cp', cp)):
            acc[k] += np.abs(v).sum(0)
        q = 10 * F
        raw['per_feature'] += np.abs(c[:, :q]).sum() + np.abs(c[:, q + 26:q + 26 + 2 * F]).sum()
        raw['magnitude'] += np.abs(c[:, q:q + 26]).sum() + np.abs(c[:, q + 26 + 2 * F:q + 26 + 2 * F + 5]).sum()
        raw['change_point'] += np.abs(c[:, q + 26 + 2 * F + 5:]).sum()
        print(f'fold {f}: {len(X)} days ({int(sh.sum())} shift days) {round(time.time() - t0)} s', flush=True)
    imp = acc['all'] / n_all; share = imp / imp.sum()
    imp_s = acc['shift_days'] / n_shift; share_s = imp_s / imp_s.sum()
    tot = sum(raw.values())
    res = dict(source='har', n_days=n_all, n_shift_days=n_shift, step=a.step, dims=DIMS,
               model_input_share={k: v / tot for k, v in raw.items()},
               features=[dict(name=names[j], label=label[j], dim=DIMS[dim[j]], share=float(share[j]), share_shift_days=float(share_s[j]),
                              direct=float(acc['direct'][j] / n_all), magnitude=float(acc['mag'][j] / n_all), change_point=float(acc['cp'][j] / n_all))
                         for j in np.argsort(-share)],
               dimensions=[dict(dim=DIMS[k], n_features=int((dim == k).sum()), share=float(share[dim == k].sum()), share_shift_days=float(share_s[dim == k].sum()),
                                per_feature=float(share[dim == k].mean())) for k in range(len(DIMS))])
    json.dump(res, open(f'{C.RESULTS}/feature_importance.json', 'w'), indent=1)
    print('model inputs, share of mean |SHAP|:', {k: round(100 * v, 1) for k, v in res['model_input_share'].items()})
    for x in res['dimensions']:
        print(f"{x['dim']:16s} {x['n_features']:3d} features  {100 * x['share']:5.1f} %  (shift days only {100 * x['share_shift_days']:5.1f} %)  per feature {100 * x['per_feature']:.2f} %")
    for x in res['features'][:25]:
        print(f"   {x['label']:42s} {x['dim']:16s} {100 * x['share']:5.2f} %  (shift days {100 * x['share_shift_days']:5.2f} %)  [{x['name']}]")
    print('done', round(time.time() - t0), 's')
