"""Real CASAS homes (raw_data/real_homes/<home>.csv) in the format the synthetic pipeline expects.

A file row is  date,time,sensor,value[,annotation]. Sensors are named after a room (hh homes) or a room and an object
(tm010). Only motion events (ON / OFF) of sensors inside the four rooms the synthetic homes instrument are kept; door
sensors and entry-way motion sensors have no counterpart in the synthetic floorplans and are dropped.

    load(home) -> r, info
        r    : dict with the keys of parse_raw_trajectories.load_raw that the feature code reads (ev_t, ev_s, ev_v, a_start, a_end, ...),
               the record cut to whole calendar days; a_act / a_loc hold the annotated activity intervals mapped to the
               19 raw labels of the synthetic data (unannotated time is not an interval)
        info : mapping (pseudo sensor -> room) for sensor_minute_features.Bursts, raw annotation intervals, record dates

Annotations come in two styles, often mixed in one file:  X="begin" ... X="end"  around an activity, and a plain  X  on
every event of the activity. Both are turned into intervals; plain labels of the same activity are chained while the next
one follows within CHAIN_MIN minutes and no other annotation lies in between.
"""
import csv
import numpy as np
import pandas as pd
from common import paths_and_constants as C
from data_processing import sensor_minute_features as F, activity_labels as V

HOMES = ['hh113', 'hh115', 'hh120', 'tm010']
CHAIN_MIN = {'Sleep': 180, 'default': 20}

_B, _D, _K, _L = 'bathroom', 'bedroom', 'kitchen_dining', 'living_work'


def room_of(sensor):
    """Room of a real sensor name, or None for sensors that are dropped (doors, entry ways)."""
    s = sensor.lower()
    if 'door' in s and 'bedroom' not in s or 'entry' in s:
        return None
    for key, room in (('bath', _B), ('bed', _D), ('kitchen', _K), ('dining', _K), ('living', _L), ('lounge', _L),
                      ('work', _L), ('office', _L)):
        if key in s:
            return room
    return None


def pseudo_sensor(sensor):
    """Sensors are grouped into at most 8 pseudo sensors (the feature code allows 8): room-level names stay as they
    are; object-level names of tm010 are grouped by room instance (BathroomA, BathroomB, ...)."""
    s = sensor
    for obj in ('Area', 'Chair', 'Sink', 'Toilet', 'Stove', 'Refrigerator', 'Bed', 'Door'):
        if s.endswith(obj) and len(s) > len(obj):
            s = s[:-len(obj)]
    if s.endswith('A') and s[:-1] in ('Bedroom', 'Kitchen', 'LivingRoom', 'Office', 'DiningRoom'):
        s = s[:-1]
    return s


# CASAS activity -> raw synthetic label (19-label vocabulary, C.ACTS). Meals: cooking, eating and washing up of a
# named meal are that meal; unnamed Cook / Eat / dishes go to the meal of the clock time. None = no counterpart (ignored).
ACT_MAP = {
    'Sleep': 'sleep', 'Sleep_Out_Of_Bed': 'nap',
    'Relax': 'relaxing', 'Watch_TV': 'relaxing', 'Read': 'relaxing', 'Phone': 'relaxing',
    'Work': 'working', 'Work_At_Table': 'working', 'Work_On_Computer': 'working', 'Work_At_Desk': 'working',
    'Entertain_Guests': 'socializing',
    'Cook_Breakfast': 'breakfast', 'Eat_Breakfast': 'breakfast', 'Wash_Breakfast_Dishes': 'breakfast',
    'Cook_Lunch': 'lunch', 'Eat_Lunch': 'lunch', 'Wash_Lunch_Dishes': 'lunch',
    'Cook_Dinner': 'dinner', 'Eat_Dinner': 'dinner', 'Wash_Dinner_Dishes': 'dinner',
    'Cook': 'MEAL', 'Eat': 'MEAL', 'Wash_Dishes': 'MEAL', 'Drink': 'snack_or_drink',
    'Morning_Meds': 'taking_medication', 'Evening_Meds': 'taking_medication', 'Take_Medicine': 'taking_medication',
    'Toilet': 'toileting', 'Bed_Toilet_Transition': 'bed_to_toilet',
    'Personal_Hygiene': 'personal_hygiene', 'Bathe': 'personal_hygiene', 'Shower': 'personal_hygiene',
    'Dress': 'dressing_grooming', 'Groom': 'dressing_grooming',
    'Laundry': 'doing_chores', 'Housekeeping': 'doing_chores',
    'Leave_Home': 'leaving_home', 'Enter_Home': 'returning_home', 'Step_Out': 'out_of_home',
    'Wakeup': None,
}
ACT_ZONE = {'sleep': _D, 'nap': _L, 'relaxing': _L, 'working': _L, 'socializing': _L, 'breakfast': _K, 'lunch': _K, 'dinner': _K,
            'snack_or_drink': _K, 'doing_chores': _L, 'taking_medication': _K, 'toileting': _B, 'bed_to_toilet': _B,
            'personal_hygiene': _B, 'dressing_grooming': _D, 'leaving_home': 'transition', 'returning_home': 'transition',
            'out_of_home': 'outside_home'}


def _meal_of(t_ms):
    h = (t_ms % 86_400_000) / 3_600_000
    return 'breakfast' if h < 10.5 else 'lunch' if h < 15.5 else 'dinner'


def read_rows(home):
    rows = []
    with open(f'{C.REAL_HOMES_RAW}/{home}.csv', newline='') as fh:
        for x in csv.reader(fh):
            if len(x) >= 4:
                rows.append((x[0] + ' ' + x[1], x[2], x[3], x[4] if len(x) > 4 else ''))
    df = pd.DataFrame(rows, columns=['ts', 'sensor', 'value', 'ann'])
    df['t'] = pd.to_datetime(df.ts, format='mixed').values.astype('datetime64[ms]').astype(np.int64)
    return df.sort_values('t', kind='stable').reset_index(drop=True)


def annotation_intervals(df):
    """[(start_ms, end_ms, casas_label)] from begin / end markers and chained plain labels."""
    a = df[df.ann != '']
    t = a.t.values; lab = a.ann.str.replace(r'="?(begin|end)"?', '', regex=True).values
    kind = np.where(a.ann.str.contains('begin').values, 'b', np.where(a.ann.str.contains('end').values, 'e', 'p'))
    out = []; open_at = {}; chain = None            # chain = [label, start, last]
    for ti, li, ki in zip(t, lab, kind):
        if ki != 'p' or chain is None or chain[0] != li or ti - chain[2] > CHAIN_MIN.get(li, CHAIN_MIN['default']) * 60_000:
            if chain is not None:
                out.append((chain[1], chain[2], chain[0])); chain = None
        if ki == 'b':
            open_at[li] = ti
        elif ki == 'e':
            out.append((open_at.pop(li, ti), ti, li))
        elif chain is None:
            chain = [li, ti, ti]
        else:
            chain[2] = ti
    if chain is not None:
        out.append((chain[1], chain[2], chain[0]))
    return sorted(out)


def load(home, verbose=False):
    df = read_rows(home)
    day0 = int(df.t.min() // 86_400_000); day1 = int(df.t.max() // 86_400_000) + 1
    t0, t1 = day0 * 86_400_000, day1 * 86_400_000
    # ---- motion events of the four rooms ---------------------------------------------------------
    room = df.sensor.map({s: room_of(s) for s in df.sensor.unique()})
    mot = df[df.value.isin(['ON', 'OFF']) & room.notna()]
    ps = mot.sensor.map(pseudo_sensor)
    names = sorted(ps.unique(), key=lambda s: (C.ROOMS.index(room_of(s)), s))
    assert len(names) <= C.MAX_SENSORS, names
    mapping = {f'M{i + 1:03d}': room_of(s) for i, s in enumerate(names)}
    r = dict(ev_t=mot.t.values.astype(np.int64), ev_s=ps.map({s: i for i, s in enumerate(names)}).values.astype(np.uint8),
             ev_v=(mot.value.values == 'ON').astype(np.uint8))
    # ---- annotated activities -> intervals in the synthetic vocabulary -----------------------------
    iv = annotation_intervals(df)
    st, en, act = [], [], []
    for s, e, l in iv:
        m = ACT_MAP.get(l)
        if m == 'MEAL':
            m = _meal_of(s)
        if m is not None:
            st.append(s); en.append(max(e, s + 1000)); act.append(m)
    # time between a Leave_Home and the next Enter_Home is out of home
    lv = [(s, e) for s, e, l in iv if l == 'Leave_Home']; et = np.array(sorted(s for s, e, l in iv if l == 'Enter_Home'))
    lv_s = np.array([s for s, e in lv])
    for i, (s, e) in enumerate(lv):
        j = np.searchsorted(et, e)
        nxt = lv_s[i + 1] if i + 1 < len(lv) else t1
        if j < len(et) and et[j] <= nxt and et[j] - e > 60_000:
            st.append(e); en.append(int(et[j])); act.append('out_of_home')
    o = np.argsort(st, kind='stable')
    r['iv_start'] = np.array(st, np.int64)[o]; r['iv_end'] = np.array(en, np.int64)[o]
    r['iv_act'] = np.array([C.AIDX[a] for a in act], np.uint8)[o]
    r['iv_loc'] = np.array([C.ZIDX[ACT_ZONE[a]] for a in act], np.uint8)[o]
    # the feature code reads the record span from a_start[0] / a_end[-1], and schedule days from d_start / d_end
    r['a_start'] = np.array([t0], np.int64); r['a_end'] = np.array([t1], np.int64)
    nd = day1 - day0
    ds = t0 + np.arange(nd) * 86_400_000                      # calendar days; they tile the record exactly
    r['d_start'] = ds; r['d_end'] = ds + 86_400_000; r['d_day'] = np.arange(nd, dtype=np.int16)
    r['d_label'] = np.zeros(nd, np.uint8); r['d_shift'] = np.zeros(nd, np.float32); r['d_temp'] = np.zeros(nd, np.float32)
    info = dict(mapping=mapping, sensors=names, t0=t0, n_days=nd, date0=str(np.datetime64(t0, 'ms'))[:10], casas=iv,
                n_rows=len(df), n_motion=len(mot), dropped=sorted(set(df.sensor[room.isna()])))
    if verbose:
        print(home, info['date0'], nd, 'days', len(mot), 'motion events', mapping, 'dropped:', info['dropped'])
    return r, info


def minute_labels(r):
    """Per-minute annotated activity on the record's minute grid: raw 19-label id, 16-class id (255 = no annotation,
    Entertain_Guests or no counterpart) and zone of the activity (255 = none). Later intervals overwrite earlier ones,
    out-of-home spans are written first so that an activity annotated inside one wins."""
    m0, n = F.minute_grid(r)
    y19 = np.full(n, 255, np.uint8); yz = np.full(n, 255, np.uint8)
    out = r['iv_act'] == C.AIDX['out_of_home']
    for sel in (out, ~out):
        for s, e, a, z in zip(r['iv_start'][sel], r['iv_end'][sel], r['iv_act'][sel], r['iv_loc'][sel]):
            i0 = int(np.floor((s - m0 * F.MIN + F.MIN // 2) / F.MIN)); i1 = int(np.floor((e - m0 * F.MIN + F.MIN // 2) / F.MIN))
            i0 = max(i0, 0); i1 = min(max(i1, i0 + 1), n)     # minutes whose midpoint lies in [s, e); at least one minute
            y19[i0:i1] = a; yz[i0:i1] = z
    y16 = np.where(y19 == 255, V.IGN, V.MAP19[np.minimum(y19, len(C.ACTS) - 1)]).astype(np.uint8)
    return y19, y16, yz
