"""Day windows of a trajectory. A day runs from 04:00 to 04:00, so that a night's sleep stays in one window.

day_grid / to_days : per-minute series -> array [day, 1440]
day_labels         : label of every window (0 normal / 1 persistent shift / 2 temporary disturbance) from shift_labels.csv:
                     the schedule day with the largest overlap with the window
PARTS, bout_starts : parts of the day and starts of bouts, used by the daily routine features
"""
import numpy as np
from data_processing import sensor_minute_features as F

DAY_START_MIN = 240  # 04:00


def day_grid(r):
    """Return (pad_front, n_days, first_window_start_minute_abs) for the trajectory's minute grid."""
    m0, n = F.minute_grid(r)
    first = m0 - ((m0 - DAY_START_MIN) % 1440)  # window start at/before m0
    nd = int(np.ceil((m0 + n - first) / 1440))
    return m0 - first, nd, first


def to_days(x, r, fill):
    pad, nd, _ = day_grid(r)
    out = np.full(nd * 1440, fill, x.dtype)
    out[pad:pad + len(x)] = x
    return out.reshape(nd, 1440)


def day_labels(r):
    """Per window: label (0 normal / 1 shift / 2 temporary), s_shift, s_temp, schedule day, coverage."""
    pad, nd, first = day_grid(r)
    ws = (first + np.arange(nd) * 1440) * F.MIN
    we = ws + 1440 * F.MIN
    lab = np.zeros(nd, np.int8); ss = np.zeros(nd, np.float32); st = np.zeros(nd, np.float32); sd = np.zeros(nd, np.int16)
    cover = np.zeros(nd, np.float32)
    for i in range(nd):
        ov = np.minimum(we[i], r['d_end']) - np.maximum(ws[i], r['d_start'])
        j = int(ov.argmax())
        lab[i] = r['d_label'][j]; ss[i] = r['d_shift'][j]; st[i] = r['d_temp'][j]; sd[i] = r['d_day'][j]
        cover[i] = np.clip(ov, 0, None).sum() / (1440 * F.MIN)
    return dict(label=lab, s_shift=ss, s_temp=st, sched_day=sd, cover=cover)


_h = (np.arange(1440) + DAY_START_MIN) / 60.0 % 24  # clock hour of each window column
PARTS = {'night': (_h >= 22) | (_h < 6), 'morn': (_h >= 6) & (_h < 12), 'aft': (_h >= 12) & (_h < 18),
         'eve': (_h >= 18) & (_h < 22)}


def bout_starts(M, mask_flat):
    """Bout starts of a boolean per-minute mask (flat over all days), as a day x minute array shaped like M."""
    f = mask_flat
    s = f & ~np.r_[False, f[:-1]]
    return s.reshape(M.shape)
