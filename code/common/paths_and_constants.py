"""Folder layout, study settings, and the fixed description of the synthetic homes
(floorplan presets, sensor -> room map, activity vocabulary, trajectory names).

All paths are relative to the folder that holds this package (`REPO`, the `code/` folder of the repository),
so the code runs from wherever that folder is placed.
"""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# ---------------------------------------------------------------------------------------------
# Folders
# ---------------------------------------------------------------------------------------------
RAW_DATA = f'{REPO}/raw_data'
SYNTHETIC_ROOTS = [f'{RAW_DATA}/synthetic_original_700',    # trajectories 00-13 of every home, and its floorplan.png
                   f'{RAW_DATA}/synthetic_added_300']       # trajectories 14-19 of every home
REAL_HOMES_RAW = f'{RAW_DATA}/real_homes'                   # one CSV file per real home

PROCESSED = f'{REPO}/processed_data'
PARSED = f'{PROCESSED}/parsed_trajectories'                 # the three CSVs of a trajectory as compact arrays
HAR_ROWS = f'{PROCESSED}/har_training_rows'                 # sampled minutes (features + labels) for the cross-home HAR models
HAR_PRED = f'{PROCESSED}/har_minute_predictions'            # predicted activity / zone / rest type of every minute
HAR_HOME = f'{PROCESSED}/har_scores_per_home'               # confusion matrices of the HAR models, one file per home
DAILY = f'{PROCESSED}/daily_features'                       # daily routine features and day labels
PROB = f'{PROCESSED}/day_state_probabilities'               # out-of-fold day-state probabilities
REAL_HOMES = f'{PROCESSED}/real_homes'                      # minute labels and HAR timelines of the real homes
MODELS = f'{REPO}/trained_models'
RESULTS = f'{REPO}/results'
FIGURES = f'{REPO}/figures'
for _d in (PARSED, HAR_ROWS, HAR_PRED, HAR_HOME, DAILY, PROB, REAL_HOMES, MODELS, RESULTS, FIGURES):
    os.makedirs(_d, exist_ok=True)

# ---------------------------------------------------------------------------------------------
# Study settings
# ---------------------------------------------------------------------------------------------
BASE_DAYS = 28      # personal baseline: the first BASE_DAYS days of every trajectory


def har_model_paths(fold):
    """Cross-home HAR models of one fold: activity (16 classes), zone (6 classes), rest type (nap vs other relaxing)."""
    return f'{MODELS}/har_activity_fold{fold}.txt', f'{MODELS}/har_zone_fold{fold}.txt', f'{MODELS}/har_rest_type_fold{fold}.txt'


def day_state_model_path(source, fold):
    """Day-state model of one fold. source: 'har' (daily features from the HAR timeline) or 'oracle' (ground-truth timeline)."""
    return f'{MODELS}/day_state_{source}_fold{fold}.txt'


# ---------------------------------------------------------------------------------------------
# Floorplan presets. Homes sharing a preset have pixel-identical floorplan.png (checked by hash).
# ---------------------------------------------------------------------------------------------
PRESET_HOMES = {
    'env_0':  ['hh101', 'hh113', 'hh126', 'tm001', 'tm018'],
    'env_8':  ['hh102', 'hh114', 'hh129', 'tm003', 'tm019'],
    'env_9':  ['hh103', 'hh115', 'hh130', 'tm005', 'tm020'],
    'env_18': ['hh104', 'hh116', 'ihs11', 'tm006', 'tm021'],
    'env_28': ['hh105', 'hh118', 'mn57', 'tm007', 'tm022'],
    'env_29': ['hh106', 'hh119', 'mn77', 'tm008', 'tm026'],
    'env_32': ['hh108', 'hh120', 'rw101', 'tm010', 'tm029'],
    'env_33': ['hh109', 'hh122', 'rw103', 'tm011', 'tm035'],
    'env_35': ['hh110', 'hh123', 'rw105', 'tm013', 'tm037'],
    'env_43': ['hh112', 'hh125', 'rw107', 'tm014', 'tm038'],
}
HOME_PRESET = {h: p for p, hs in PRESET_HOMES.items() for h in hs}

# Functional zones (same names as the `loc` column of activity_intervals.csv)
ZONES = ['bathroom', 'bedroom', 'kitchen_dining', 'living_work', 'transition', 'outside_home']
ZIDX = {z: i for i, z in enumerate(ZONES)}
ROOMS = ['bathroom', 'bedroom', 'kitchen_dining', 'living_work']  # the four rooms that carry sensors

# Sensor -> room, read off each preset's floorplan.png: every PIR sits ~0.3 m inside a corner of
# one room rectangle; the sensor is assigned to the room that contains it (or, for the two env_29
# and two env_18 sensors drawn just outside a rectangle edge, the room whose corner it sits at).
_B, _D, _K, _L = 'bathroom', 'bedroom', 'kitchen_dining', 'living_work'
SENSOR_ZONE = {
    'env_0':  {'M001': _B, 'M002': _B, 'M003': _D, 'M004': _D, 'M005': _K, 'M006': _K, 'M007': _L, 'M008': _L},
    'env_8':  {'M001': _B, 'M002': _B, 'M003': _D, 'M004': _D, 'M005': _K, 'M006': _K, 'M007': _L, 'M008': _L},
    'env_9':  {'M001': _B, 'M002': _B, 'M003': _D, 'M004': _D, 'M005': _K, 'M006': _K, 'M007': _L, 'M008': _L},
    'env_18': {'M001': _B, 'M002': _D, 'M003': _D, 'M004': _K, 'M005': _K, 'M006': _K, 'M007': _L, 'M008': _L},
    'env_28': {'M001': _B, 'M002': _B, 'M003': _D, 'M004': _D, 'M005': _K, 'M006': _K, 'M007': _L, 'M008': _L},
    'env_29': {'M001': _B, 'M002': _D, 'M003': _D, 'M004': _K, 'M005': _K, 'M006': _K, 'M007': _L, 'M008': _L},
    'env_32': {'M001': _B, 'M002': _D, 'M003': _K, 'M004': _K, 'M005': _L},
    'env_33': {'M001': _B, 'M002': _D, 'M003': _K, 'M004': _K, 'M005': _L, 'M006': _L},
    'env_35': {'M001': _B, 'M002': _D, 'M003': _K, 'M004': _K, 'M005': _L, 'M006': _L},
    'env_43': {'M001': _B, 'M002': _D, 'M003': _D, 'M004': _K, 'M005': _K, 'M006': _L, 'M007': _L},
}
MAX_SENSORS = 8

def sensor_zone(home):
    return SENSOR_ZONE[HOME_PRESET[home]]

HOMES = sorted(HOME_PRESET)      # the 50 synthetic homes

# Activity vocabulary of the synthetic data: the 19 raw `act` labels of activity_intervals.csv
ACTS = ['sleep', 'nap', 'relaxing', 'working', 'socializing', 'breakfast', 'lunch', 'dinner',
        'snack_or_drink', 'doing_chores', 'taking_medication', 'toileting', 'bed_to_toilet',
        'personal_hygiene', 'dressing_grooming', 'entering_or_leaving_home', 'leaving_home',
        'returning_home', 'out_of_home']
AIDX = {a: i for i, a in enumerate(ACTS)}


# ---------------------------------------------------------------------------------------------
# Trajectories. A trajectory is one simulated year of one home: <home>/<trajectory>, e.g. hh101/07_delirium.
#   00, 01 : baselines (01 contains temporary disturbances)       02-05 : lifestyle shifts
#   06-13  : health or medication scenarios                       14-19 : added set, one lifestyle shift plus 4-5 short disturbances
# ---------------------------------------------------------------------------------------------
def scenarios(home):
    """Trajectory names of a home, from the raw data folders; if the raw data are not there, from the parsed trajectories."""
    found = {d for root in SYNTHETIC_ROOTS if os.path.isdir(f'{root}/{home}')
             for d in os.listdir(f'{root}/{home}') if os.path.isdir(f'{root}/{home}/{d}')}
    if not found:
        found = {f[len(home) + 2:-4] for f in os.listdir(PARSED) if f.startswith(f'{home}__') and f.endswith('.npz')}
    return sorted(found)


def run_dir(home, scen):
    """Raw data folder of one trajectory."""
    for root in SYNTHETIC_ROOTS:
        if os.path.isdir(f'{root}/{home}/{scen}'):
            return f'{root}/{home}/{scen}'
    raise FileNotFoundError(f'{home}/{scen}')


def all_runs():
    return [(h, s) for h in HOMES for s in scenarios(h)]


def scen_kind(scen):
    """'baseline_clean' | 'baseline_temp' | 'life' | 'health'"""
    i = int(scen[:2])
    return 'baseline_clean' if i == 0 else 'baseline_temp' if i == 1 else 'life' if (i <= 5 or i >= 14) else 'health'


def scen_batch(scen):
    """0 = original trajectory (00-13), 1 = added trajectory (14-19)."""
    return int(int(scen[:2]) >= 14)


def scen_name(scen):
    """Scenario type. Added trajectories ('17_sleep_delay_temp_mix') carry the original lifestyle type ('big_sleep_delay')."""
    n = scen.split('_', 1)[1]
    return 'big_' + n[:-len('_temp_mix')] if n.endswith('_temp_mix') else n
