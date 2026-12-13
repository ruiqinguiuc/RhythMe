"""Cross-home HAR models: LightGBM on the burst-context features of sampled minutes (room-level descriptors, 146
features), 5 folds by household - the models of a fold never see its 10 held-out homes.

Three models per fold -> trained_models/har_{activity,zone,rest_type}_fold<f>.txt
    activity  : 16 classes
    zone      : 6 zones
    rest type : nap (1) vs other relaxing (0), trained on the minutes whose raw label is nap or relaxing
Every model is scored on the sampled rows of the held-out homes -> results/har_cross_home.json (confusion matrices:
cm activity, cmz zone, cmn rest type). A model file that exists is not trained again.
usage: python modeling/train_cross_home_har.py [--folds 0,1,2,3,4 --rounds 160 --lr 0.1]
"""
import os, sys, json, time, argparse
import numpy as np
import lightgbm as lgb
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C, household_folds as D
from data_processing import activity_labels as V

P = dict(objective='multiclass', learning_rate=0.1, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
         bagging_fraction=0.7, bagging_freq=1, lambda_l2=1.0, max_bin=127, seed=2026, verbose=-1, num_threads=8)
PB = dict(objective='binary', learning_rate=0.1, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8, bagging_fraction=0.7,
          bagging_freq=1, lambda_l2=1.0, max_bin=127, seed=2026, verbose=-1, num_threads=8)
NAP, RELAX = C.AIDX['nap'], C.AIDX['relaxing']


def load_rows(runs):
    """Sampled rows of the given trajectories (room-level feature columns): X, activity, zone, home index, feature names, raw label."""
    Xs, ys, yzs, hs, y19 = [], [], [], [], []
    for h, s in runs:
        d = np.load(f'{C.HAR_ROWS}/{h}__{s}.npz')
        X = d['X'][:, d['zone_cols']]
        Xs.append(X); ys.append(d['y']); yzs.append(d['yz']); hs.append(np.full(len(X), C.HOMES.index(h), np.int16)); y19.append(d['y19'])
    names = [str(d['names'][i]) for i in d['zone_cols']]
    return np.concatenate(Xs), np.concatenate(ys), np.concatenate(yzs), np.concatenate(hs), names, np.concatenate(y19)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folds', default='0,1,2,3,4')
    ap.add_argument('--rounds', type=int, default=160); ap.add_argument('--lr', type=float, default=0.1)
    a = ap.parse_args()
    fold_of = D.home_folds(); t0 = time.time()
    res_path = f'{C.RESULTS}/har_cross_home.json'
    res = json.load(open(res_path)) if os.path.exists(res_path) else {}
    for f in [int(x) for x in a.folds.split(',')]:
        mfp, mzp, mnp = C.har_model_paths(f)
        tr_runs = [(h, s) for h in C.HOMES if fold_of[h] != f for s in C.scenarios(h)]
        te_runs = [(h, s) for h in C.HOMES if fold_of[h] == f for s in C.scenarios(h)]
        if not os.path.exists(mfp) or not os.path.exists(mzp) or not os.path.exists(mnp):
            X, y, yz, _, names, y19 = load_rows(tr_runs)
            p = dict(P, learning_rate=a.lr)
            if not os.path.exists(mfp):
                ok = y != V.IGN
                lgb.train(dict(p, num_class=V.NA), lgb.Dataset(X[ok], y[ok], feature_name=names), a.rounds).save_model(mfp)
            if not os.path.exists(mzp):
                ok = yz != V.IGN
                lgb.train(dict(p, num_class=6), lgb.Dataset(X[ok], yz[ok], feature_name=names), a.rounds).save_model(mzp)
            if not os.path.exists(mnp):   # auxiliary rest-type model: nap (1) vs other relaxing (0)
                ok = np.isin(y19, [NAP, RELAX])
                lgb.train(dict(PB, learning_rate=a.lr), lgb.Dataset(X[ok], (y19[ok] == NAP).astype(int), feature_name=names), a.rounds).save_model(mnp)
            del X
        X, y, yz, hh, _, y19 = load_rows(te_runs)
        pa = lgb.Booster(model_file=mfp).predict(X).argmax(1); pz = lgb.Booster(model_file=mzp).predict(X).argmax(1)
        ok = y != V.IGN; okz = yz != V.IGN
        cm = np.bincount(y[ok].astype(int) * V.NA + pa[ok], minlength=V.NA ** 2).reshape(V.NA, V.NA)
        cmz = np.bincount(yz[okz].astype(int) * 6 + pz[okz], minlength=36).reshape(6, 6)
        okn = np.isin(y19, [NAP, RELAX]); pn = lgb.Booster(model_file=mnp).predict(X[okn]) > 0.5; tn = y19[okn] == NAP
        cmn = np.bincount(tn.astype(int) * 2 + pn, minlength=4).reshape(2, 2)
        res[str(f)] = dict(cm=cm.tolist(), cmz=cmz.tolist(), cmn=cmn.tolist())
        print(f'   rest-type (nap vs relaxing): nap recall {cmn[1, 1] / cmn[1].sum():.3f} precision {cmn[1, 1] / max(cmn[:, 1].sum(), 1):.3f}', flush=True)
        sa, sz = V.cm_scores(cm), V.cm_scores(cmz)
        print(f"fold {f}: activity {sa['top1']:.2f}/{sa['macro_f1']:.2f}  zone {sz['top1']:.2f}/{sz['macro_f1']:.2f}  {round(time.time() - t0)}s", flush=True)
        json.dump(res, open(res_path, 'w'))
    cm = sum(np.array(v['cm']) for v in res.values()); cmz = sum(np.array(v['cmz']) for v in res.values())
    sa, sz = V.cm_scores(cm), V.cm_scores(cmz)
    print(f"all folds {sorted(res)}: activity {sa['top1']:.2f}/{sa['macro_f1']:.2f}  zone {sz['top1']:.2f}/{sz['macro_f1']:.2f}")
    print('per-class F1', dict(zip(V.ACTS16, np.round(sa['f1'], 1))))


if __name__ == '__main__':
    main()
