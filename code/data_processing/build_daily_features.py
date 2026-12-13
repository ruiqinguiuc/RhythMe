"""Daily routine features and day labels of every synthetic trajectory
-> processed_data/daily_features/<home>__<trajectory>.npz

    oracle : X_oracle - features from the ground-truth activity timeline (16 classes; socializing -> 'other'),
             B_gt     - ground-truth daily value of the six behaviour indices,
             label, s_shift, s_temp, sched_day, cover - label of every day window
    har    : X_har    - features from the HAR timeline (processed_data/har_minute_predictions); run it after
                        modeling/personalize_har_and_label_minutes.py
usage: python data_processing/build_daily_features.py oracle|har
"""
import os, sys, time
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C
from data_processing import (parse_raw_trajectories as RAW, activity_labels as V, day_windows as R,
                             daily_routine_features as VR)


def job(args):
    h, s, mode = args
    p = f'{C.DAILY}/{h}__{s}.npz'
    r = RAW.load_raw(h, s)
    d = dict(np.load(p)) if os.path.exists(p) else {}       # the other mode's arrays are kept
    if mode == 'oracle':
        a16, zone, a19 = V.gt_minute16(r)
        a16 = np.where(a16 == V.IGN, VR.OTHER, a16).astype(np.uint8)
        Xo, no = VR.daily_features(a16, zone, r, nap=(a19 == C.AIDX['nap']).astype(np.float32))
        d.update(X_oracle=Xo, names_oracle=np.array(no), B_gt=VR.behaviour_indices_gt(a19, zone, r), **R.day_labels(r))
    else:
        assert 'label' in d, 'run the oracle mode first (it writes the day labels)'
        rel = V.A16['relaxing']
        hp = np.load(f'{C.HAR_PRED}/{h}__{s}.npz')
        # rest-type score: probability that a minute predicted `relaxing` is a nap
        d['X_har'], nm = VR.daily_features(hp['act_p'], hp['zone_p'], r, nap=np.where(hp['act_p'] == rel, hp['nap_p'] / 255.0, 0.0))
        d['names_har'] = np.array(nm)
    np.savez_compressed(p, **d)
    return 1


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'oracle'
    assert mode in ('oracle', 'har'), 'usage: build_daily_features.py oracle|har'
    t0 = time.time()
    with ProcessPoolExecutor(4) as ex:
        n = sum(ex.map(job, [(h, s, mode) for h, s in C.all_runs()], chunksize=4))
    print(mode, n, 'trajectories in', round(time.time() - t0), 's')
