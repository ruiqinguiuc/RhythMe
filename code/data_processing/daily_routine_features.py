"""Daily routine features from a per-minute activity / zone timeline, and the six behaviour indices.

daily_features(act, zone, r, nap)    : 109 features per day window (durations, bout counts, part-of-day structure, rest
                                       bouts, zones, main sleep period, clock times) from a 16-class activity timeline
                                       and a 6-zone timeline. Ground-truth timeline -> source 'oracle', HAR output ->
                                       source 'har'. Class id 16 = 'other' (ground-truth socializing; never predicted).
behaviour_indices_gt(act19, zone, r) : daily value of the six behaviours whose change is reported, from the raw
                                       ground-truth timeline (19 labels).
Day windows run 04:00 -> 04:00 (day_windows.py).
"""
import numpy as np
from common import paths_and_constants as C
from data_processing import day_windows as R, activity_labels as V

A = V.A16
OTHER = V.NA
MEALS = ['breakfast', 'lunch', 'dinner', 'snack_or_drink']
PARTS = R.PARTS
_h = (np.arange(1440) + R.DAY_START_MIN) / 60.0 % 24
DAYTIME = (_h >= 10) & (_h < 20)

# the six behaviour changes: (key, label, direction of the change)
BEHAVIOURS = [('day_sleep', 'More daytime sleep', +1), ('night_sleep', 'Less night sleep', -1), ('toilet', 'More toileting', +1),
              ('out', 'Fewer outings', -1), ('out_morning', 'More morning outings', +1), ('eat', 'More eating occasions', +1)]
BKEYS = [b[0] for b in BEHAVIOURS]
BSIGN = np.array([b[2] for b in BEHAVIOURS], np.float32)


def _runs(mask_flat):
    d = np.diff(np.r_[0, mask_flat.astype(np.int8), 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)


def _main_sleep(flat_sleepish, nd):
    """Length (min) of the longest sleep run that ends in the first 12 h of each window, wake / bed clock position."""
    rs, re = _runs(flat_sleepish)
    wake = np.full(nd, np.nan, np.float32); bed = wake.copy(); mlen = wake.copy(); longest = np.zeros(nd, np.float32)
    idx = np.full(nd, -1)
    if len(rs):
        ln = re - rs
        day_end = (re - 1) // 1440; pos_end = (re - 1) % 1440
        for dd in range(nd):
            c = np.flatnonzero((day_end == dd) & (pos_end < 720))
            if len(c):
                j = c[ln[c].argmax()]; idx[dd] = j
                wake[dd] = pos_end[j] / 60.0; bed[dd] = (rs[j] - dd * 1440) / 60.0; mlen[dd] = ln[j]
        np.maximum.at(longest, np.clip(rs // 1440, 0, nd - 1), ln)
    return wake, bed, mlen, longest, idx, rs, re


def daily_features(act, zone, r, nap=None):
    """act, zone: per-minute class ids on the minute grid of record r (255 = unknown).
    nap: optional per-minute rest-type score in [0, 1] (probability that a relaxing minute is a nap).
    Returns (X[day, feature], feature names); a day with fewer than 720 known minutes is NaN."""
    M = R.to_days(act, r, 255); Z = R.to_days(zone, r, 255)
    nd = len(M)
    flatA = M.reshape(-1); flatZ = Z.reshape(-1)
    f, names = [], []

    def add(x, nm):
        f.append(np.asarray(x, np.float32)); names.append(nm)

    starts = lambda mask_flat: R.bout_starts(M, mask_flat)
    for a in V.ACTS16:
        add((M == A[a]).sum(1), f'min_{a}')
    sleep = M == A['sleep']; rest = M == A['relaxing']; out = M == A['out_of_home']
    meal_flat = np.isin(flatA, [A[m] for m in MEALS])
    toil_flat = np.isin(flatA, [A['toileting'], A['bed_to_toilet']])
    add(meal_flat.reshape(M.shape).sum(1), 'min_dining_total')
    add(toil_flat.reshape(M.shape).sum(1), 'min_toilet_total')
    home_active = ~sleep & ~rest & ~out & (M != 255)
    add(home_active.sum(1), 'min_home_active')
    # bout counts
    for a in ['toileting', 'bed_to_toilet', 'taking_medication', 'out_of_home', 'sleep', 'relaxing', 'working', 'doing_chores',
              'personal_hygiene', 'dressing_grooming'] + MEALS:
        add(starts(flatA == A[a]).sum(1), f'n_{a}')
    meal_s = starts(meal_flat); toilet_s = starts(toil_flat); out_s = starts(flatA == A['out_of_home'])
    add(meal_s.sum(1), 'n_meals_total'); add(toilet_s.sum(1), 'n_toilet_total')
    switch = (flatA != np.r_[flatA[:1], flatA[:-1]]).reshape(M.shape)
    add(switch.sum(1), 'n_switches')
    # day-part structure
    for p, col in PARTS.items():
        add(sleep[:, col].sum(1), f'sleep_{p}'); add(rest[:, col].sum(1), f'rest_{p}')
        add(home_active[:, col].sum(1), f'active_{p}'); add(out[:, col].sum(1), f'out_{p}')
        add(toilet_s[:, col].sum(1), f'ntoilet_{p}'); add(switch[:, col].sum(1), f'nswitch_{p}')
        add(meal_s[:, col].sum(1), f'nmeal_{p}'); add(out_s[:, col].sum(1), f'nout_{p}')
    # daytime rest structure (the merged class relaxing contains naps: long, still bouts are the trace they leave)
    add(sleep[:, DAYTIME].sum(1), 'sleep_daytime')
    add((sleep | rest)[:, DAYTIME].sum(1), 'rest_or_sleep_daytime')
    rs, re = _runs(flatA == A['relaxing'])
    ln = re - rs
    mid = (rs + re) // 2
    dday = np.clip(mid // 1440, 0, nd - 1); dcol = DAYTIME[mid % 1440]
    for thr in (30, 60, 90):
        sel = dcol & (ln >= thr)
        add(np.bincount(dday[sel], minlength=nd), f'n_rest_bouts_ge{thr}_daytime')
        add(np.bincount(dday[sel], weights=ln[sel], minlength=nd), f'min_rest_bouts_ge{thr}_daytime')
    lr = np.zeros(nd, np.float32); np.maximum.at(lr, dday[dcol], ln[dcol]); add(lr, 'longest_rest_bout_daytime')
    add(np.bincount(dday[dcol], weights=ln[dcol], minlength=nd) / np.maximum(np.bincount(dday[dcol], minlength=nd), 1), 'mean_rest_bout_daytime')
    add((rest & (Z == C.ZIDX['bedroom']))[:, DAYTIME].sum(1), 'rest_bedroom_daytime')
    add((rest & (Z == C.ZIDX['living_work']))[:, DAYTIME].sum(1), 'rest_living_daytime')
    # auxiliary rest-type score: expected nap minutes (soft counts), nap bouts, and the daytime-sleep total
    if nap is not None:
        N = R.to_days(nap.astype(np.float32), r, 0.0)
        add(N.sum(1), 'nap_min'); add(N[:, DAYTIME].sum(1), 'nap_min_daytime')
        for p in ('morn', 'aft', 'eve'):
            add(N[:, PARTS[p]].sum(1), f'nap_{p}')
        hard = N > 0.5
        add(hard.sum(1), 'nap_hard_min'); add(R.bout_starts(M, hard.reshape(-1)).sum(1), 'nap_n')
        add(N.sum(1) + sleep[:, DAYTIME].sum(1), 'nap_plus_daytime_sleep')
    # zones
    for z in C.ZONES:
        add((Z == C.ZIDX[z]).sum(1), f'zmin_{z}')
    zsw = (flatZ != np.r_[flatZ[:1], flatZ[:-1]]).reshape(Z.shape)
    add(zsw.sum(1), 'n_zone_changes')
    add(R.bout_starts(Z, flatZ == C.ZIDX['bathroom']).sum(1), 'n_bathroom_visits')
    add(R.bout_starts(Z, flatZ == C.ZIDX['kitchen_dining']).sum(1), 'n_kitchen_visits')
    add((Z == C.ZIDX['bedroom'])[:, ~PARTS['night']].sum(1), 'bedroom_daytime')
    # main sleep period
    slp_flat = np.isin(flatA, [A['sleep'], A['bed_to_toilet']])
    wake, bed, mlen, longest, idx, rs2, re2 = _main_sleep(slp_flat, nd)
    b2t = np.r_[0, np.cumsum(R.bout_starts(M, flatA == A['bed_to_toilet']).reshape(-1))]
    nwake = np.array([b2t[re2[j]] - b2t[rs2[j]] if j >= 0 else np.nan for j in idx], np.float32)
    add(wake, 't_wake'); add(bed, 't_bed'); add(mlen, 'main_sleep_len'); add(nwake, 'main_sleep_interruptions'); add(longest, 'longest_sleep_run')

    def first_time(mask):
        return np.where(mask.any(1), mask.argmax(1) / 60.0, np.nan)

    def last_time(mask):
        return np.where(mask.any(1), (1439 - mask[:, ::-1].argmax(1)) / 60.0, np.nan)

    mm = meal_flat.reshape(M.shape)
    add(first_time(mm), 't_first_meal'); add(last_time(mm), 't_last_meal')
    add(first_time(out), 't_first_out'); add(last_time(out), 't_last_out')
    add(first_time(M == A['taking_medication']), 't_first_med'); add(first_time(M == A['personal_hygiene']), 't_first_hygiene')
    X = np.stack(f, 1)
    X[(M != 255).sum(1) < 720] = np.nan
    return X, names


def behaviour_indices_gt(act19, zone, r):
    """Ground-truth daily value of the six behaviour indices, from the raw 19-label timeline.
        day_sleep   : minutes of nap, plus minutes of sleep between 10:00 and 20:00
        night_sleep : length of the main night sleep period (longest sleep run ending before 16:00; toilet trips in bed do not break it)
        toilet      : number of toilet visits (toileting + bed_to_toilet bouts)
        out         : number of outings (out_of_home bouts)
        out_morning : minutes out of home between 06:00 and 12:00
        eat         : number of eating occasions (breakfast, lunch, dinner, snack_or_drink bouts)
    """
    G = C.AIDX
    M = R.to_days(act19, r, 255); nd = len(M); flat = M.reshape(-1)
    nap = M == G['nap']; slp = M == G['sleep']
    day_sleep = nap.sum(1) + slp[:, DAYTIME].sum(1)
    _, _, mlen, _, _, _, _ = _main_sleep(np.isin(flat, [G['sleep'], G['bed_to_toilet']]), nd)
    toilet = R.bout_starts(M, np.isin(flat, [G['toileting'], G['bed_to_toilet']])).sum(1)
    outb = np.isin(flat, [G['out_of_home']])
    n_out = R.bout_starts(M, outb).sum(1)
    out_morn = (M == G['out_of_home'])[:, PARTS['morn']].sum(1)
    eat = R.bout_starts(M, np.isin(flat, [G[m] for m in MEALS])).sum(1)
    B = np.stack([day_sleep, mlen, toilet, n_out, out_morn, eat], 1).astype(np.float32)
    B[(M != 255).sum(1) < 720] = np.nan
    return B
