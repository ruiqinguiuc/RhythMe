"""The four real CASAS homes (raw_data/real_homes) scored by the pipeline that was trained on the synthetic homes.

Stage `har` - activity / zone timelines of every home:
    zero : the cross-home HAR model as trained on the synthetic homes; no real label is used
    ft   : the same model fine-tuned on the annotated minutes of the home's baseline (its first 28 occupied days), the
           recipe of the synthetic study. The baseline days themselves are labelled by cross-fitting (4 blocks of 7 days,
           each labelled by a model that did not see it), so the baseline is not labelled better than the days after it.
           The number of fine-tuning rounds is chosen on the same cross-fit (baseline labels only).
    ann  : the annotated activities themselves (reference: a perfect activity timeline)
    -> processed_data/real_homes/<home>.npz, results/real_homes_har.json
Stage `detect` - daily features -> z-scores against the baseline -> the day-state fold model that did not train on the
synthetic home of the same name -> persistent shift when P(shift) exceeds the threshold calibrated on the synthetic
baseline trajectories on k = 7 consecutive days. No behaviour step (the real homes have no label for it).
    -> results/real_homes_detection.json
usage: python modeling/detect_shifts_in_real_homes.py har [home,home,...]
       python modeling/detect_shifts_in_real_homes.py detect
"""
import os, sys, json, time, warnings
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C, household_folds as D
from data_processing import (sensor_minute_features as F, day_windows as R, activity_labels as V,
                             daily_routine_features as VR, real_home_loader as RD)
from modeling import personal_baseline_normalization as SD
warnings.filterwarnings('ignore')

OUT = C.REAL_HOMES
NB = C.BASE_DAYS
K = 7
STAGES = (0, 20, 40, 80, 160)
NAP, RELAX, OUTH = C.AIDX['nap'], C.AIDX['relaxing'], C.AIDX['out_of_home']
# ground truth given with the data: first day of the reported behaviour change (see README.md)
TRUTH = {'hh120': dict(onset='2012-03-05', label='reported change', note='meals 0.4 -> 1.6 h/day, kitchen 0.9 -> 1.9 h, wake-up 07:06 -> 08:06'),
         'hh113': dict(onset='2011-08-01', label='reported change', note='relax 3.5 -> 1.3 h/day, out 5 -> 6-7 h; later a slow seasonal drift of bedroom time'),
         'hh115': dict(onset='2012-04-14', label='reported change (last week)', note='10 stable months; last week +3.9 h out, -2.5 h sleep; leaves on 2012-04-20'),
         'tm010': dict(onset='2019-04-18', label='guests arrive', second='2019-05-03', second_label='guests gone, more time out',
                       note='guests for about two weeks, afterwards out 4.3 -> 5.9 h/day')}


def windows(r):
    """Day windows (04:00 -> 04:00) of a record: complete ones, occupied ones, and the baseline = first NB occupied."""
    pad, nd, first = R.day_grid(r)
    cover = R.day_labels(r)['cover']
    w = ((r['ev_t'] // F.MIN - first) // 1440).astype(int)
    ev = np.bincount(w[r['ev_v'] == 1], minlength=nd)[:nd]
    valid = cover >= 0.95
    occ = ev >= 0.05 * np.median(ev[valid])
    idx = np.flatnonzero(valid & occ)[:NB]
    base = np.zeros(nd, bool); base[idx] = True
    return dict(pad=pad, nd=nd, first=first, valid=valid, occupied=occ, base=base, base_end=int(idx[-1]) + 1, ev=ev)


def date_of(info, w):
    """Calendar date on which day window w starts (window 1 starts at 04:00 of the first date of the record)."""
    return str(np.datetime64(info['date0']) + np.timedelta64(int(w) - 1, 'D'))


def window_of(info, date):
    """Index of the day window that starts on a calendar date (inverse of date_of)."""
    return int((np.datetime64(date) - np.datetime64(info['date0'])) / np.timedelta64(1, 'D')) + 1


def zone_labels(r, info, y19):
    """Reference location per minute: outside_home while annotated out, transition while leaving / entering, otherwise
    the room of the motion sensor that fired last."""
    lastz = F.last_active_room(r, None, info['mapping'])
    n = len(lastz); idx = np.where(lastz >= 0, np.arange(n), -1); last = np.maximum.accumulate(idx)
    z = np.where(last >= 0, lastz[np.maximum(last, 0)], 255).astype(np.uint8)
    z[y19 == OUTH] = C.ZIDX['outside_home']
    z[np.isin(y19, [C.AIDX['leaving_home'], C.AIDX['returning_home'], C.AIDX['entering_or_leaving_home']])] = C.ZIDX['transition']
    return z


def scores(y, p, k):
    ok = y != V.IGN
    cm = np.bincount(y[ok].astype(np.int64) * k + p[ok], minlength=k * k).reshape(k, k)
    s = V.cm_scores(cm)
    return dict(top1=float(s['top1']), macro_f1=float(s['macro_f1']), n=int(s['n']), rec=[float(x) for x in s['rec']], support=cm.sum(1).tolist())


def har_home(home, threads=4):
    import lightgbm as lgb
    from modeling import personalize_har_and_label_minutes as H
    from modeling.har_fine_tuning import fit, fit_binary
    t0 = time.time()
    r, info = RD.load(home)
    y19, y16, _ = RD.minute_labels(r); yz = zone_labels(r, info, y19)
    W = windows(r); m0, n = F.minute_grid(r)
    win = (np.arange(n) + W['pad']) // 1440
    b = F.Bursts(r, home, mapping=info['mapping'])
    feats = lambda ii: F.burst_minute_features(r, b, ii, K=2, G=5, use_zone=True, use_sens=False)[0]
    f = D.home_folds()[home]                                   # the cross-home model that did not see the synthetic namesake
    mfp, mzp, mnpath = C.har_model_paths(f)
    P_ = dict(num_threads=threads)
    mg, mzg, mng = (lgb.Booster(model_file=p, params=P_) for p in (mfp, mzp, mnpath))
    n_act, n_zone, n_nap = mg.current_iteration(), mzg.current_iteration(), mng.current_iteration()
    # ---- zero-shot ----------------------------------------------------------------------------------
    zero, _ = H.label_minutes(r, b, mg, mzg, mng, n_act, n_zone)
    # ---- fine-tuning on the baseline, cross-fitted in 4 blocks of days -------------------------------
    bw = np.flatnonzero(W['base']); blocks = np.array_split(bw, 4)
    idx = np.flatnonzero(W['base'][win]); Xb = feats(idx)
    blk = np.zeros(len(idx), int)
    for j, bl in enumerate(blocks):
        blk[np.isin(win[idx], bl)] = j
    ya, yzb, y19b = y16[idx], yz[idx], y19[idx]
    okn = np.isin(y19b, [NAP, RELAX]); tn = (y19b == NAP)

    def fit_nap(sel):
        s = sel & okn
        if tn[s].sum() < 50 or (~tn[s]).sum() < 50:            # too few annotated naps: keep the cross-home rest-type model
            return mng
        return fit_binary(Xb[s], tn[s], mnpath, 40, threads=threads)

    cv = {'act': {st: [] for st in STAGES}, 'zone': {st: [] for st in STAGES}}
    bm = []
    for j in range(4):
        tr, te = blk != j, blk == j
        ma = fit(Xb[tr], ya[tr], V.NA, mfp, STAGES[-1], threads=threads); mz = fit(Xb[tr], yzb[tr], 6, mzp, STAGES[-1], threads=threads)
        pa = {st: ma.predict(Xb[te], num_iteration=n_act + st).argmax(1) for st in STAGES}
        pz = {st: mz.predict(Xb[te], num_iteration=n_zone + st).argmax(1) for st in STAGES}
        for st in STAGES:
            cv['act'][st].append(((pa[st] == ya[te])[ya[te] != V.IGN].sum(), (ya[te] != V.IGN).sum()))
            cv['zone'][st].append(((pz[st] == yzb[te])[yzb[te] != V.IGN].sum(), (yzb[te] != V.IGN).sum()))
        bm.append((te, pa, pz, fit_nap(tr)))
    acc = {k: {st: float(sum(a for a, _ in v) / max(sum(c for _, c in v), 1)) for st, v in d.items()} for k, d in cv.items()}
    sa = max(STAGES, key=lambda st: acc['act'][st]); sz = max(STAGES, key=lambda st: acc['zone'][st])
    cut = lambda m, it: lgb.Booster(model_str=m.model_to_string(num_iteration=it), params=P_)
    ma = cut(fit(Xb, ya, V.NA, mfp, STAGES[-1], threads=threads), n_act + sa) if sa else mg
    mz = cut(fit(Xb, yzb, 6, mzp, STAGES[-1], threads=threads), n_zone + sz) if sz else mzg
    mn = fit_nap(np.ones(len(idx), bool))
    ft, _ = H.label_minutes(r, b, ma, mz, mn, n_act, n_zone)
    ft = {k: v.copy() for k, v in ft.items()}
    for te, pa, pz, mnj in bm:                                 # baseline minutes: cross-fitted labels
        a = pa[sa].astype(np.uint8); ft['act_p'][idx[te]] = a; ft['zone_p'][idx[te]] = pz[sz].astype(np.uint8)
        napp = np.zeros(int(te.sum()), np.uint8); rel = a == V.A16['relaxing']
        if rel.any():
            napp[rel] = np.round(255 * mnj.predict(Xb[te][rel])).astype(np.uint8)
        ft['nap_p'][idx[te]] = napp
    # ---- accuracy against the annotations -------------------------------------------------------------
    post = win >= W['base_end']; inb = W['base'][win]
    res = dict(home=home, fold=int(f), n_days=int(W['valid'].sum()), base_days=[date_of(info, bw[0]), date_of(info, bw[-1])],
               base_end=W['base_end'], annotated_share=float((y19 != 255).mean()), cv_acc=acc, rounds_act=int(sa), rounds_zone=int(sz),
               sensors=info['sensors'], mapping=info['mapping'], dropped=info['dropped'],
               nap_model='fine-tuned' if mn is not mng else 'cross-home',
               zero=dict(act_post=scores(y16[post], zero['act_p'][post], V.NA), zone_post=scores(yz[post], zero['zone_p'][post], 6),
                         act_base=scores(y16[inb], zero['act_p'][inb], V.NA)),
               ft=dict(act_post=scores(y16[post], ft['act_p'][post], V.NA), zone_post=scores(yz[post], ft['zone_p'][post], 6),
                       act_base=scores(y16[inb], ft['act_p'][inb], V.NA)))
    np.savez_compressed(f'{OUT}/{home}.npz', y19=y19, y16=y16, yz=yz, **{f'{k[:-2]}_zero': v for k, v in zero.items()},
                        **{f'{k[:-2]}_ft': v for k, v in ft.items()})
    print(f"{home}: {round(time.time() - t0)} s | activity top-1 after the baseline: zero-shot {res['zero']['act_post']['top1']:.1f} %, fine-tuned "
          f"{res['ft']['act_post']['top1']:.1f} % (baseline cross-fit {res['ft']['act_base']['top1']:.1f} %, {sa} rounds) | zone {res['zero']['zone_post']['top1']:.1f} -> "
          f"{res['ft']['zone_post']['top1']:.1f} % ({sz} rounds) | cv {{{', '.join(f'{st}: {100 * a:.1f}' for st, a in acc['act'].items())}}}", flush=True)
    return res


def detect_home(home, tau, models, cohort, limit=None, empty='drop'):
    """Day-state probabilities and the persistent-shift decision of one home, for the three timelines.
    limit: use only the first `limit` day windows of the record (robustness checks).
    empty: 'drop' - days on which the home is unoccupied (almost no motion) are taken out of the day sequence: they are not
           scored, and the windows, the whole-record context and the k-consecutive-days rule run over the days at home;
           'keep' - they are ordinary days (an empty home then counts as a large deviation from the baseline)."""
    from modeling import day_state_model as S, shift_onset_and_behaviour as O
    r, info = RD.load(home); W = windows(r); h = np.load(f'{OUT}/{home}.npz'); f = D.home_folds()[home]
    rel = V.A16['relaxing']; out = {}
    tl = {'ft': (h['act_ft'], h['zone_ft'], np.where(h['act_ft'] == rel, h['nap_ft'] / 255.0, 0.0), 'har'),
          'zero': (h['act_zero'], h['zone_zero'], np.where(h['act_zero'] == rel, h['nap_zero'] / 255.0, 0.0), 'har'),
          'ann': (np.where(h['y16'] == V.IGN, VR.OTHER, h['y16']).astype(np.uint8), np.where(h['yz'] == 255, C.ZIDX['bedroom'], h['yz']).astype(np.uint8),
                  (h['y19'] == NAP).astype(np.float32), 'oracle')}
    for name, (act, zone, nap, src) in tl.items():
        if src not in models:
            continue
        X, names = VR.daily_features(act, zone, r, nap=nap)
        assert [f'a:{x}' for x in names] == [str(x) for x in cohort[src]['names']], 'feature set differs from the synthetic cohort'
        T = len(X) if limit is None else min(limit, len(X)); X = X[:T]
        valid = W['valid'][:T] & ~np.all(np.isnan(X), 1)
        # unoccupied days are taken out of the day sequence: windows, context and the k-day rule run over the days at home
        keep = np.ones(T, bool) if empty == 'keep' else ~(W['valid'][:T] & ~W['occupied'][:T])
        ki = np.flatnonzero(keep); vk = valid[ki]; bk = W['base'][:T][ki] & vk
        Z, _, _ = SD.normalise(X[ki][None], vk[None], base=bk[None], stats=dict(cohort=cohort[src]['cohort'], mu_med=cohort[src]['mu_med']))
        Fw = np.concatenate([S.win_feats(Z, 'bi', 28, True), S.ctx_feats(Z, vk[None])], 2)[0]
        Pk = models[src][f].predict(Fw).astype(np.float32)
        be = int(np.searchsorted(ki, W['base_end']))               # position of the first day after the baseline
        uk = vk & (np.arange(len(ki)) >= be)
        seg, _, _ = O.detect(Pk[None], dict(use=uk[None], meta=dict(kind=np.array(['real'])), base=be), K, tau=tau[src])
        sk = np.where(uk, Pk[:, 1], -np.inf) > tau[src]
        dd = np.diff(np.r_[0, sk.astype(np.int8), 0]); a, e = np.flatnonzero(dd == 1), np.flatnonzero(dd == -1)
        runs = [(int(x), int(y)) for x, y in zip(a, e) if y - x >= K]
        P = np.full((T, 3), np.nan, np.float32); P[ki] = Pk
        use = np.zeros(T, bool); use[ki] = uk
        z5 = np.full(T, np.nan, np.float32); z5[ki] = np.sort(np.abs(Z[0]), 1)[:, -5:].mean(1)
        pred = Pk.argmax(1)
        nn = lambda v: [None if np.isnan(x) else round(float(x), 4) for x in v]
        out[name] = dict(source=src, tau=float(tau[src]), detected=bool(seg[0] >= 0),
                         onset=date_of(info, ki[seg[0]]) if seg[0] >= 0 else None, onset_day=int(ki[seg[0]]) if seg[0] >= 0 else -1,
                         alarm=date_of(info, ki[runs[0][0] + K - 1]) if runs else None,
                         segments=[dict(start=date_of(info, ki[x]), end=date_of(info, ki[y - 1]), days=y - x) for x, y in runs],
                         n_scored=int(uk.sum()), share_above=float(sk[uk].mean()) if uk.any() else None,
                         longest_run=int(max((y - x for x, y in zip(a, e)), default=0)),
                         share_pred={st: float((pred[uk] == i).mean()) if uk.any() else None for i, st in enumerate(S.STATES)},
                         p_shift=nn(P[:, 1]), p_temp=nn(P[:, 2]), use=use.tolist(), dev=nn(z5))
    meta = dict(home=home, fold=int(f), date0=date_of(info, 0), n_windows=int(T), base_end=W['base_end'], base_end_date=date_of(info, W['base_end']),
                base=[date_of(info, w) for w in np.flatnonzero(W['base'])], unoccupied=[date_of(info, w) for w in np.flatnonzero(W['valid'] & ~W['occupied'])],
                truth=TRUTH[home], dates=[date_of(info, w) for w in range(T)])
    return dict(meta=meta, **out)


if __name__ == '__main__':
    stage = sys.argv[1]
    assert stage in ('har', 'detect'), 'usage: detect_shifts_in_real_homes.py har|detect'
    if stage == 'har':
        res = {h: har_home(h) for h in (sys.argv[2].split(',') if len(sys.argv) > 2 else RD.HOMES)}
        p = f'{C.RESULTS}/real_homes_har.json'
        json.dump({**(json.load(open(p)) if os.path.exists(p) else {}), **res}, open(p, 'w'), indent=1)
    else:
        import lightgbm as lgb
        srcs = [s for s in ('har', 'oracle') if os.path.exists(f'{C.RESULTS}/routine_shift_{s}.json')]      # sources whose day-state model is trained
        homes = [h for h in RD.HOMES if os.path.exists(f'{OUT}/{h}.npz')]
        tau = {s: json.load(open(f'{C.RESULTS}/routine_shift_{s}.json'))['o2']['tau'] for s in srcs}
        cohort = {s: dict(np.load(f'{C.PROCESSED}/cohort_normalization_{s}.npz')) for s in srcs}
        folds = {D.home_folds()[h] for h in homes}
        models = {s: {f: lgb.Booster(model_file=C.day_state_model_path(s, f)) for f in folds} for s in srcs}
        res = {h: detect_home(h, tau, models, cohort) for h in homes}
        # specificity check: the same detection on the record cut just before the reported change (for tm010: before the
        # guests leave, the start of the persistent part). An alarm here cannot be due to the reported change.
        brief = lambda d: {k: {kk: v[kk] for kk in ('detected', 'onset', 'alarm', 'n_scored', 'share_above', 'longest_run', 'segments')}
                           for k, v in d.items() if k != 'meta'}
        for h in homes:
            info = RD.load(h)[1]; t = TRUTH[h]
            res[h]['before_reported_change'] = brief(detect_home(h, tau, models, cohort, limit=window_of(info, t.get('second', t['onset']))))
            res[h]['empty_days_kept'] = brief(detect_home(h, tau, models, cohort, empty='keep'))   # sensitivity: unoccupied days as ordinary days
        if 'hh113' in homes:
            res['hh113_first365'] = detect_home('hh113', tau, models, cohort, limit=366)
        json.dump(res, open(f'{C.RESULTS}/real_homes_detection.json', 'w'))
        for h, v in res.items():
            m = v['meta']
            print(f"\n{h}: record {m['dates'][1]} .. {m['dates'][-1]}, baseline until {m['base'][-1]}, change reported from {m['truth']['onset']}")
            for name in ('ft', 'zero', 'ann'):
                if name not in v:
                    continue
                o = v[name]
                print(f"   {name:4s} detected {str(o['detected']):5s} onset {o['onset']} alarm {o['alarm']} | days above threshold {100 * o['share_above']:.0f} % of {o['n_scored']}"
                      f" | predicted normal/shift/temporary {100 * o['share_pred']['normal']:.0f}/{100 * o['share_pred']['shift']:.0f}/{100 * o['share_pred']['temporary']:.0f} %"
                      f" | segments {[(s['start'], s['days']) for s in o['segments']][:6]}")
                if 'before_reported_change' in v:
                    q = v['before_reported_change'][name]
                    print(f"        record cut before the reported change: detected {q['detected']}, {q['n_scored']} scored days, longest run above the threshold {q['longest_run']} d"
                          + (f", alarm {q['alarm']}" if q['detected'] else ''))
                    q = v['empty_days_kept'][name]
                    if m['unoccupied']:
                        print(f"        unoccupied days kept as ordinary days: detected {q['detected']}, onset {q['onset']}, alarm {q['alarm']}, segments {[(x['start'], x['days']) for x in q['segments']][:5]}")
