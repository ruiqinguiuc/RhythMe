"""Parse the three CSV files of every synthetic trajectory (sensor events, activity intervals, day labels) into one
compact .npz file:  raw_data/synthetic_*/<home>/<trajectory>/*.csv -> processed_data/parsed_trajectories/<home>__<trajectory>.npz

Every later step reads a trajectory with load_raw(home, trajectory), which parses it on first use.
usage: python data_processing/parse_raw_trajectories.py
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # top folder of the code
from common import paths_and_constants as C


def parsed_path(home, scen):
    return f'{C.PARSED}/{home}__{scen}.npz'


def parse_trajectory(home, scen):
    """Arrays of one trajectory. Times are integer milliseconds; sensors, activities and zones are indices
    (sensor M001 -> 0, activity -> index in C.ACTS, zone -> index in C.ZONES; day label 0 normal / 1 shift / 2 temporary).
      ev_*  sensor events, sorted by time      a_*  activity intervals      d_*  schedule days (shift_labels.csv)"""
    d = C.run_dir(home, scen)
    ev = pd.read_csv(f'{d}/sensor_events.csv', usecols=['timestamp', 'sensor_id', 'value'])
    t = pd.to_datetime(ev.timestamp).values.astype('datetime64[ms]').astype(np.int64)
    sid = ev.sensor_id.str[1:].astype(np.int16).values - 1
    val = (ev.value.values == 'ON').astype(np.uint8)
    o = np.argsort(t, kind='stable')
    a = pd.read_csv(f'{d}/activity_intervals.csv')
    a_s = pd.to_datetime(a.start).values.astype('datetime64[ms]').astype(np.int64)
    a_e = pd.to_datetime(a.end).values.astype('datetime64[ms]').astype(np.int64)
    sl = pd.read_csv(f'{d}/shift_labels.csv')
    lab = sl.label.map({'normal': 0, 'shift': 1, 'temporary': 2}).values.astype(np.uint8)
    np.savez_compressed(
        parsed_path(home, scen),
        ev_t=t[o], ev_s=sid[o].astype(np.uint8), ev_v=val[o],
        a_start=a_s, a_end=a_e, a_act=a.act.map(C.AIDX).values.astype(np.uint8),
        a_loc=a['loc'].map(C.ZIDX).values.astype(np.uint8), a_day=a.day.values.astype(np.int16),
        d_day=sl.day.values.astype(np.int16), d_shift=sl.s_shift.values.astype(np.float32),
        d_temp=sl.s_temp.values.astype(np.float32), d_label=lab,
        d_start=pd.to_datetime(sl.start).values.astype('datetime64[ms]').astype(np.int64),
        d_end=pd.to_datetime(sl.end).values.astype('datetime64[ms]').astype(np.int64))


def load_raw(home, scen):
    p = parsed_path(home, scen)
    if not os.path.exists(p):
        parse_trajectory(home, scen)
    return dict(np.load(p))


def job(hs):
    h, s = hs
    if not os.path.exists(parsed_path(h, s)):
        parse_trajectory(h, s)
    return 1


if __name__ == '__main__':
    t0 = time.time()
    with ProcessPoolExecutor(8) as ex:
        n = sum(ex.map(job, C.all_runs(), chunksize=4))
    print(n, 'trajectories parsed in', round(time.time() - t0), 's')
