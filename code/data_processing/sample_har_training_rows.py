"""Training rows of the cross-home HAR models: 2,500 randomly sampled minutes of every trajectory with their
burst-context features and labels -> processed_data/har_training_rows/<home>__<trajectory>.npz

    X          features (room-level and raw-sensor burst descriptors; the models use the room-level columns `zone_cols`)
    y, yz      activity (16 classes) and zone (6) of the minute, 255 = ignored
    y19        raw activity label (19); the rest-type model (nap vs other relaxing) is trained on it
    minute     index of the sampled minute on the trajectory's minute grid
usage: python data_processing/sample_har_training_rows.py
"""
import os, sys, time, zlib
import numpy as np
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C
from data_processing import parse_raw_trajectories as RAW, sensor_minute_features as F, activity_labels as V

N = 2500


def job(hs):
    h, s = hs
    p = f'{C.HAR_ROWS}/{h}__{s}.npz'
    if os.path.exists(p):
        return 0
    r = RAW.load_raw(h, s)
    m0, n = F.minute_grid(r)
    rng = np.random.default_rng(zlib.crc32(f'final_{h}__{s}'.encode()))
    pick = np.sort(rng.choice(n, size=N, replace=False))
    y, yz = V.minute_labels16(r)
    y19 = V.minute_labels19(r)[0]
    b = F.Bursts(r, h)
    X, names, _ = F.burst_minute_features(r, b, pick, K=2, G=5, use_zone=True, use_sens=True)
    _, nz, _ = F.burst_minute_features(r, b, pick[:2], K=2, G=5, use_zone=True, use_sens=False)
    zc = np.array([names.index(x) for x in nz], np.int16)
    np.savez_compressed(p, X=X, y=y[pick], yz=yz[pick], minute=pick.astype(np.int32), names=np.array(names), zone_cols=zc, y19=y19[pick])
    return 1


if __name__ == '__main__':
    t0 = time.time()
    with ProcessPoolExecutor(6) as ex:
        n = sum(ex.map(job, C.all_runs(), chunksize=4))
    print(n, 'trajectories sampled in', round(time.time() - t0), 's')
