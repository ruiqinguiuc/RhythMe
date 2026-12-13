"""Digest of all results: HAR, day state, persistent-shift detection, onset and behaviour on the 1,000 synthetic
trajectories, and the four real homes. Reads the result files of the modelling steps.
-> results/summary.json (numbers), results/summary.txt (the printed digest)
usage: python analysis/summarize_results.py
"""
import os, sys, json
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C
from data_processing import activity_labels as V

J = lambda p: json.load(open(p))
pc = lambda x: None if x is None else round(100 * x, 1)
LINES = []


def say(*parts):
    line = ' '.join(str(p) for p in parts)
    print(line); LINES.append(line)


def har():
    """HAR scores: cross-home models on sampled rows of held-out homes; personalised models on every labelled minute."""
    g = J(f'{C.RESULTS}/har_cross_home.json')
    cm = sum(np.array(v['cm']) for v in g.values()); cmz = sum(np.array(v['cmz']) for v in g.values())
    a, z = V.cm_scores(cm), V.cm_scores(cmz)
    out = dict(cross_home_sampled=dict(act_top1=a['top1'], act_f1=a['macro_f1'], zone_top1=z['top1'], zone_f1=z['macro_f1'], n=a['n'],
                                       act_top1_fold=[V.cm_scores(np.array(g[str(f)]['cm']))['top1'] for f in range(5)]))
    tot = {b: np.zeros((V.NA, V.NA)) for b in (0, 1)}; totz = {b: np.zeros((6, 6)) for b in (0, 1)}
    per = {}; sg = np.zeros((V.NA, V.NA)); sf = np.zeros((V.NA, V.NA)); refs = {}
    for h in C.HOMES:
        d = np.load(f'{C.HAR_HOME}/{h}.npz'); hc = np.zeros((V.NA, V.NA))
        for s in C.scenarios(h):
            b = C.scen_batch(s); tot[b] += d[f'{s}|act_p']; totz[b] += d[f'{s}|zone_p']; hc += d[f'{s}|act_p']
        per[h] = V.cm_scores(hc)['top1']; sg += d['samp|act_global']; sf += d['samp|act_ft']
        bad = [x for x in d['refs'] if not (x == '00_baseline=01_baseline' or (not x.startswith('00_baseline=') and x.endswith('=00_baseline')))]
        if bad:
            refs[h] = sorted({x.split('=')[1] for x in bad})
    for nm, c, cz in (('all', tot[0] + tot[1], totz[0] + totz[1]), ('original', tot[0], totz[0]), ('added', tot[1], totz[1])):
        a, z = V.cm_scores(c), V.cm_scores(cz)
        out[f'personalised_{nm}'] = dict(act_top1=a['top1'], act_f1=a['macro_f1'], zone_top1=z['top1'], zone_f1=z['macro_f1'], n=a['n'])
    a = V.cm_scores(tot[0] + tot[1])
    out['personalised_all']['rec_cls'] = dict(zip(V.ACTS16, np.round(a['rec'], 1).tolist()))
    out['personalised_home'] = dict(min=min(per.values()), max=max(per.values()), median=float(np.median(list(per.values()))),
                                    lowest=sorted(per, key=per.get)[:3])
    out['sampled_rows_other_trajectories'] = dict(cross_home=V.cm_scores(sg)['top1'], fine_tuned=V.cm_scores(sf)['top1'])
    out['gate_non_default'] = refs
    return out



if __name__ == '__main__':
    res = dict(n_runs=len(C.all_runs()), base_days=C.BASE_DAYS)
    res['har'] = har()
    for s in ('har', 'oracle'):
        if os.path.exists(f'{C.RESULTS}/routine_shift_{s}.json'):
            res[f'routine_shift_{s}'] = J(f'{C.RESULTS}/routine_shift_{s}.json')
    for f in ('real_homes_har', 'real_homes_detection'):
        if os.path.exists(f'{C.RESULTS}/{f}.json'):
            r = J(f'{C.RESULTS}/{f}.json')
            if f == 'real_homes_detection':   # keep the decisions, drop the daily series
                r = {h: {k: ({kk: vv for kk, vv in v.items() if kk not in ('p_shift', 'p_temp', 'use', 'dev')} if k != 'meta'
                             else {kk: vv for kk, vv in v.items() if kk not in ('dates', 'base')}) for k, v in d.items()} for h, d in r.items()}
            res[f] = r
    json.dump(res, open(f'{C.RESULTS}/summary.json', 'w'), indent=1, default=float)

    h = res['har']; m = res['routine_shift_har']; d = m['day_all']; o = m['o2']
    say(f"== Synthetic homes: {res['n_runs']} trajectories, personal baseline {res['base_days']} days, held-out homes ==")
    say(f"HAR cross-home (sampled rows): activity {h['cross_home_sampled']['act_top1']:.2f} % top-1 / {h['cross_home_sampled']['act_f1']:.2f} macro-F1, "
        f"zone {h['cross_home_sampled']['zone_top1']:.2f} / {h['cross_home_sampled']['zone_f1']:.2f}")
    for nm in ('all', 'original', 'added'):
        p = h[f'personalised_{nm}']
        say(f"HAR personalised, every minute, {nm:8s}: activity {p['act_top1']:.2f} / {p['act_f1']:.2f}, zone {p['zone_top1']:.2f} / {p['zone_f1']:.2f}  ({p['n'] / 1e6:.1f} M minutes)")
    say('   homes:', {k: (round(float(x), 2) if isinstance(x, float) else x) for k, x in h['personalised_home'].items()}, '| consistency gate, non-default reference:', h['gate_non_default'])
    say(f"Day state: {m['n_days']} days, accuracy {pc(d['acc'])} %, macro-F1 {d['macro_f1']:.3f}, recall normal / shift / temporary {pc(d['rec_normal'])} / {pc(d['rec_shift'])} / {pc(d['rec_temporary'])} %, "
        f"precision {pc(d['prec_normal'])} / {pc(d['prec_shift'])} / {pc(d['prec_temporary'])} %")
    say(f"   original 700: {pc(m['day_original']['acc'])} % (temporary recall {pc(m['day_original']['rec_temporary'])} %) | added 300: {pc(m['day_added']['acc'])} % "
        f"(temporary recall {pc(m['day_added']['rec_temporary'])} %, precision {pc(m['day_added']['prec_temporary'])} %)")
    say('   temporary recall by episode length (days):', {k: f"{pc(x['recall'])} % of {x['n']}" for k, x in m['temp_recall_by_episode_len'].items()})
    say(f"Persistent shifts (k = {o['k']}, threshold {o['tau']:.3f}): detected {pc(o['detected'])} % of {o['n_shift']} (original {pc(o['detected_original'])} %, added {pc(o['detected_added'])} %), "
        f"baselines flagged {pc(o['flagged_baseline'])} %, temporary-only trajectories flagged {pc(o['flagged_temp_only'])} % of {o['n_temp_only']}")
    for nm in ('all', 'original', 'added'):
        x = o[f'onset_{nm}']
        say(f"   onset {nm:8s}: median |error| {x['median_abs']:.0f} d, within 7 d {pc(x['within7'])} %, > 30 d late {pc(x['late30'])} %, > 30 d early {pc(x['early30'])} %  (n = {x['n']})")
    say('   main behaviour change (detected shifts):', {k: f"{pc(x['acc_detected'])} % of {x['n']}" for k, x in o['behaviour'].items() if k.startswith('pred')})
    if o.get('conditions'):
        c = o['conditions']['pred']
        say(f"   scenario type (detected shifts, {c['n_classes']} types): top-1 {pc(c['top1_detected'])} %, top-3 {pc(c['top3_detected'])} %")
    if 'routine_shift_oracle' in res:
        mo = res['routine_shift_oracle']
        say(f"Reference, ground-truth activity timeline: days {pc(mo['day_all']['acc'])} %, detected {pc(mo['o2']['detected'])} %, onset median {mo['o2']['onset_all']['median_abs']:.0f} d")
    if 'real_homes_har' in res:
        say('== Real homes ==')
        for hm, r in res['real_homes_har'].items():
            say(f"{hm}: HAR after the baseline, zero-shot {r['zero']['act_post']['top1']:.1f} % -> fine-tuned {r['ft']['act_post']['top1']:.1f} % (macro-F1 {r['ft']['act_post']['macro_f1']:.1f}); "
                f"zone {r['zero']['zone_post']['top1']:.1f} -> {r['ft']['zone_post']['top1']:.1f} %")
    if 'real_homes_detection' in res:
        for hm, r in res['real_homes_detection'].items():
            say(f"{hm}: reported change {r['meta']['truth']['onset']}, baseline until {r['meta']['base_end_date']} (exclusive), {len(r['meta']['unoccupied'])} unoccupied days")
            for k in ('ft', 'zero', 'ann'):
                if k in r:
                    x = r[k]; q = r.get('before_reported_change', {}).get(k); e = r.get('empty_days_kept', {}).get(k)
                    say(f"   {k:4s} detected {x['detected']}, onset {x['onset']}, alarm {x['alarm']}, {pc(x['share_above'])} % of {x['n_scored']} days above the threshold, first segments {[(s_['start'], s_['days']) for s_ in x['segments']][:3]}"
                        + (f" | cut before the reported change: detected {q['detected']} (longest run {q['longest_run']} d)" if q else '')
                        + (f" | empty days kept: detected {e['detected']}, alarm {e['alarm']}" if e and r['meta']['unoccupied'] else ''))
    open(f'{C.RESULTS}/summary.txt', 'w').write('\n'.join(LINES) + '\n')
