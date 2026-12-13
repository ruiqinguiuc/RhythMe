"""Per-minute features of a trajectory from its motion-sensor events (burst-context features).

Events are grouped into bursts (a new burst starts after a gap of more than 9 s between events). A minute is described
by the bursts around it and by its position inside the interval between two bursts: `Bursts`, `burst_minute_features`.
Everything is computed on the 1-minute grid of the trajectory (`minute_grid`).
"""
import numpy as np
from common import paths_and_constants as C

MIN = 60_000  # ms
BURST_GAP_MS = 9_000
NZ = 4  # rooms with sensors


# ------------------------------------------------------------------------------------------------
# minute grid, clock features, sensor -> room
# ------------------------------------------------------------------------------------------------
def minute_grid(r):
    m0 = int(r['a_start'][0] // MIN)
    m1 = int(-(-r['a_end'][-1] // MIN))
    return m0, m1 - m0


def time_features(r):
    """hour-of-day (float), sin/cos, day-of-week, weekend for every minute."""
    m0, n = minute_grid(r)
    m = m0 + np.arange(n)
    hod = (m % 1440) / 60.0
    dow = ((m // 1440) + 3) % 7  # 1970-01-01 was a Thursday -> Monday = 0
    ang = 2 * np.pi * hod / 24
    return np.c_[hod, np.sin(ang), np.cos(ang), dow, np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7),
                 (dow >= 5)].astype(np.float32)

TIME_NAMES = ['hod', 'hod_sin', 'hod_cos', 'dow', 'dow_sin', 'dow_cos', 'weekend']


def sensor_to_zone_idx(home, mapping=None):
    """Array[8] sensor index -> room index (0..3)."""
    mp = mapping or C.sensor_zone(home)
    z = np.zeros(C.MAX_SENSORS, np.int64)
    for s in range(C.MAX_SENSORS):
        z[s] = C.ROOMS.index(mp.get(f'M{s + 1:03d}', 'living_work'))
    return z


def last_active_room(r, home, mapping=None):
    """Room (0..3) of the last motion sensor that switched ON inside each minute; -1 = no ON event in that minute."""
    m0, n = minute_grid(r)
    z = sensor_to_zone_idx(home, mapping)[r['ev_s']]
    mi = (r['ev_t'] // MIN - m0).astype(np.int64)
    on = (r['ev_v'] == 1) & (mi >= 0) & (mi < n)
    lastz = np.full(n, -1, np.int64)
    lastz[mi[on]] = z[on]  # events are time-sorted -> last write wins
    return lastz


# ------------------------------------------------------------------------------------------------
# bursts
# ------------------------------------------------------------------------------------------------
class Bursts:
    """Burst table of one trajectory: one row per burst, with room-level and raw-sensor descriptors.
    mapping: sensor name -> room, for a home that is not one of the synthetic homes (real homes)."""

    def __init__(self, r, home, mapping=None):
        t, s, v = r['ev_t'], r['ev_s'].astype(np.int64), r['ev_v'].astype(np.int64)
        n_ev = len(t)
        new = np.r_[True, np.diff(t) > BURST_GAP_MS]
        si = np.flatnonzero(new)
        nb = len(si)
        bid = np.cumsum(new) - 1
        self.n = nb
        self.start = t[si]
        self.end = np.r_[t[si[1:] - 1], t[-1]]
        dur = (self.end - self.start) / 1000.0
        z = sensor_to_zone_idx(home, mapping)[s]
        on = v == 1
        trel = (t - self.start[bid]) / 1000.0
        tend = (self.end[bid] - t) / 1000.0
        # ON duration of every ON event = time to the next OFF of the same sensor
        ondur = np.zeros(n_ev)
        for k in range(C.MAX_SENSORS):
            ix = np.flatnonzero(s == k)
            if len(ix) < 2:
                continue
            d = np.diff(t[ix]) / 1000.0
            sel = (v[ix[:-1]] == 1) & (v[ix[1:]] == 0)
            ondur[ix[:-1][sel]] = np.minimum(d[sel], 60.0)

        def per(group, G, w=None, sel=None):
            key = bid * G + group
            if sel is not None:
                key = key[sel]; w = None if w is None else w[sel]
            return np.bincount(key, weights=w, minlength=nb * G).reshape(nb, G)

        def first_t(group, G):
            a = np.full(nb * G, np.inf); np.minimum.at(a, (bid * G + group)[on], trel[on]); a = a.reshape(nb, G)
            a[np.isinf(a)] = -1; return a

        def last_off(group, G):
            a = np.full(nb * G, np.inf); np.minimum.at(a, (bid * G + group)[~on], tend[~on]); a = a.reshape(nb, G)
            a[np.isinf(a)] = -1; return a

        n_on = np.bincount(bid, weights=on, minlength=nb)
        fz = {}
        fz['dur'] = dur
        fz['n_on'] = n_on
        sens_on = per(s, C.MAX_SENSORS, sel=on) > 0
        zone_on = per(z, NZ, sel=on)
        fz['n_sens'] = sens_on.sum(1)
        fz['n_zone'] = (zone_on > 0).sum(1)
        self.zone_feats = np.c_[zone_on, first_t(z, NZ), last_off(z, NZ), per(z, NZ, w=ondur, sel=on)]
        self.sens_feats = np.c_[per(s, C.MAX_SENSORS, sel=on), first_t(s, C.MAX_SENSORS),
                                last_off(s, C.MAX_SENSORS), per(s, C.MAX_SENSORS, w=ondur, sel=on)]
        # first / last-ON / last-OFF zone and sensor
        first_ev = si
        last_ev = np.r_[si[1:] - 1, n_ev - 1]
        lon = np.full(nb, -1, np.int64); np.maximum.at(lon, bid[on], np.flatnonzero(on))
        lon = np.where(lon >= 0, lon, first_ev)
        self.cat_zone = np.c_[z[first_ev], z[lon], z[last_ev]]
        self.cat_sens = np.c_[s[first_ev], s[lon], s[last_ev]]
        self.scal = np.c_[np.log1p(dur), n_on, fz['n_sens'], fz['n_zone']]
        # inter-burst interval that follows each burst (minutes)
        self.gap = np.r_[np.diff(self.start), r['a_end'][-1] - self.start[-1]] / MIN


ZN = ['bath', 'bed', 'kit', 'liv']
BURST_ZONE_NAMES = (['ldur', 'n_on', 'n_sens', 'n_zone'] + [f'{k}_{z}' for k in ('non', 'first', 'lastoff', 'ondur') for z in ZN]
                    + ['first_zone', 'laston_zone', 'lastoff_zone'])
BURST_SENS_NAMES = ([f'{k}_s{i}' for k in ('non', 'first', 'lastoff', 'ondur') for i in range(1, 9)]
                    + ['first_sens', 'laston_sens', 'lastoff_sens'])


def burst_matrix(b, use_zone=True, use_sens=False):
    cols, names = [], []
    if use_zone:
        cols += [b.scal, b.zone_feats, b.cat_zone]; names += BURST_ZONE_NAMES
    else:
        cols += [b.scal]; names += BURST_ZONE_NAMES[:4]
    if use_sens:
        cols += [b.sens_feats, b.cat_sens]; names += BURST_SENS_NAMES
    return np.concatenate(cols, 1).astype(np.float32), names


def burst_minute_features(r, b, minutes, K=2, G=5, use_zone=True, use_sens=False):
    """Features for the given minute indices (relative to the trajectory's minute grid).

    interval k = [burst k start, burst k+1 start). A minute belongs to the interval containing its
    midpoint. Features: position inside the interval, lengths of intervals k-G..k+G, descriptors of
    bursts k-K..k+K (burst k+1 is the one that ends the interval), burst density and long-gap context.
    use_zone: room-level burst descriptors; use_sens: raw-sensor descriptors as well. Returns (X, feature names, k).
    """
    m0, n = minute_grid(r)
    tmid = (m0 + minutes) * MIN + MIN // 2
    k = np.searchsorted(b.start, tmid, side='right') - 1
    pre = k < 0
    k = np.clip(k, 0, b.n - 1)
    BM, bnames = burst_matrix(b, use_zone, use_sens)
    nextstart = np.r_[b.start[1:], r['a_end'][-1]]
    since = (tmid - b.start[k]) / MIN
    to_end = (nextstart[k] - tmid) / MIN
    T = time_features(r)[minutes]
    hod_start = ((b.start[k] % 86_400_000) / 3_600_000.0)
    cols = [np.c_[since, to_end, b.gap[k], hod_start], T]
    names = ['since_start', 'to_end', 'ivl_len', 'hod_ivl_start'] + TIME_NAMES
    # neighbouring interval lengths
    gp = np.pad(b.gap, (G, G), constant_values=-1)
    for o in range(-G, G + 1):
        if o == 0:
            continue
        cols.append(gp[k + o + G][:, None]); names.append(f'gap{o:+d}')
    # neighbouring burst descriptors (raw-sensor descriptors only for bursts -1, 0, +1 to save memory)
    BMp = np.pad(BM, ((K, K + 1), (0, 0)), constant_values=-1)
    is_s = np.array([nm in BURST_SENS_NAMES for nm in bnames])
    for o in range(-K, K + 1):
        keep = np.ones(len(bnames), bool) if abs(o) <= 1 else ~is_s
        cols.append(BMp[k + o + K][:, keep]); names += [f'b{o:+d}_{nm}' for nm, kp in zip(bnames, keep) if kp]
    # burst density around the minute
    st = b.start
    for w in (30, 120, 480):
        lo = np.searchsorted(st, tmid - w * MIN); hi = np.searchsorted(st, tmid + w * MIN)
        cols.append(np.c_[k + 1 - lo, hi - (k + 1)]); names += [f'nb_past{w}', f'nb_next{w}']
    # long-gap context: last / next interval >= 120 min
    long_idx = np.flatnonzero(b.gap >= 120)
    if len(long_idx):
        pi = np.searchsorted(long_idx, k, side='left') - 1  # last long interval strictly before k
        ni = np.searchsorted(long_idx, k, side='right')     # next long interval strictly after k
        has_p = pi >= 0; has_n = ni < len(long_idx)
        pj = long_idx[np.clip(pi, 0, len(long_idx) - 1)]; nj = long_idx[np.clip(ni, 0, len(long_idx) - 1)]
        since_long = np.where(has_p, (tmid - nextstart[pj]) / MIN, -1)
        to_long = np.where(has_n, (b.start[nj] - tmid) / MIN, -1)
        cols.append(np.c_[since_long, np.where(has_p, b.gap[pj], -1), to_long, np.where(has_n, b.gap[nj], -1)])
    else:
        cols.append(np.full((len(k), 4), -1.0))
    names += ['since_long_end', 'last_long_len', 'to_long_start', 'next_long_len']
    X = np.concatenate([np.asarray(c, np.float32).reshape(len(k), -1) for c in cols], 1)
    X[pre, :4] = -1
    return X, names, k
