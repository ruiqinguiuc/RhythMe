# Raw data

```
raw_data/
├── synthetic_original_700/     50 homes x 14 trajectories, one floorplan per home
│   └── hh101/
│       ├── floorplan.png
│       ├── 00_baseline/
│       │   ├── activity_intervals.csv
│       │   ├── sensor_events.csv
│       │   └── shift_labels.csv
│       ├── 01_baseline/
│       └── ...
├── synthetic_added_300/        the same 50 homes x 6 more trajectories (numbered 14 to 19)
│   └── hh101/
│       ├── 14_grandchild_care_temp_mix/
│       └── ...
└── real_homes/                 hh113.csv, hh115.csv, hh120.csv, tm010.csv
```

The CSV files of the synthetic trajectories take about 11 GB on disk. The main README shows how to clone the
repository without them.

## Synthetic trajectories

The RhythMe synthetic activity and PIR dataset: 50 virtual homes, 20 trajectories per home, 365 schedule days per
trajectory (starting on 2025-03-03 in simulated time). The trajectories of a home share its floorplan, its sensors
and its typical weekday and weekend routine.

### Homes and floorplans

`floorplan.png` is a top view of the virtual home. The data use 10 floorplan presets, each assigned to 5 homes.
Coloured areas are the bedroom, bathroom, kitchen and living room; red dots labelled `M001`, `M002`, ... are the
motion sensors (5 to 8 per home) and match `sensor_id` in `sensor_events.csv`. A sensor's range can reach into a
neighbouring room. Sensor ids are only unique within a home.

### Trajectories

| Number | Name | Content |
|---|---|---|
| `00` | `baseline` | the home's routine with normal day-to-day variability |
| `01` | `baseline` | the routine with temporary disturbances |
| `02` to `05` | `big_*` | four lifestyle changes (the set differs between homes), e.g. `big_retirement`, `big_dog_walks` |
| `06` to `13` | condition name | eight health or medication scenarios (the set differs between homes), e.g. `mci_early`, `drug_hypnotic` |
| `14` to `19` | `*_temp_mix` | the added set: days 0 to 59 are normal; then 4 to 5 temporary disturbances, at least 14 normal days apart; then one lifestyle change that lasts to the end |

Temporary disturbances of the added set:

| Type | Change in the schedule | Length |
|---|---|---|
| Visitor | more afternoon socialising and kitchen activity | 2 to 5 days |
| Travel | the resident is away; no sensor switches on | 3 to 10 days |
| Cold | later wake-up, more naps, fewer outings | 5 to 8 days |
| Bad weather | some planned outings are cancelled | 2 to 5 days |
| Clock change | the schedule moves earlier or later, then returns | 4 days |

Day labels over all 365,000 schedule days of the 1,000 trajectories: `normal` 52.8 %, `shift` 44.0 %,
`temporary` 3.2 %.

### Files of one trajectory

`activity_intervals.csv`: one row per activity (the ground truth).

| Column | Meaning |
|---|---|
| `home_id`, `run_id` | home and trajectory, e.g. `hh101`, `hh101__00_baseline` |
| `day` | schedule day, 0 to 364 |
| `activity_id` | id of the activity within the trajectory |
| `act` | activity, one of 19 labels, e.g. `sleep`, `taking_medication`, `out_of_home` |
| `loc` | zone of the activity: `bathroom`, `bedroom`, `kitchen_dining`, `living_work`, `transition`, `outside_home` |
| `start`, `end` | start and end time |

`sensor_events.csv`: one row per state change of a sensor. Only changes are recorded, so an activity can pass
without any event.

| Column | Meaning |
|---|---|
| `home_id`, `run_id` | home and trajectory |
| `timestamp` | time of the change |
| `sensor_id` | sensor on the floorplan, e.g. `M004` |
| `value` | `ON` or `OFF` |

`shift_labels.csv`: one row per schedule day.

| Column | Meaning |
|---|---|
| `home_id`, `run_id`, `day` | home, trajectory, schedule day |
| `start`, `end` | start and end of the schedule day (it can cross midnight) |
| `label` | `normal`, `shift` (a persistent change is in effect) or `temporary` (a temporary disturbance is in effect) |
| `s_shift`, `s_temp` | strength of the persistent and of the temporary change; 0 = not in effect |

To join the files, use `home_id` and `run_id`. An event belongs to the activity with `start <= timestamp < end`.

## Real homes

Four single-resident homes of the CASAS smart-home project. One row is `date,time,sensor,value[,annotation]`. Sensors
are named after a room (`Bedroom`, `Kitchen`, ...) or, in `tm010`, after a room and an object. Activity annotations
mark the begin and end of an activity (`Sleep="begin"` ... `Sleep="end"`) or label single events.

| Home | Record | Reported change in routine |
|---|---|---|
| `hh113` | 2011-06-15 to 2012-11-05 | from 2011-08-01: less relaxing (3.5 to 1.3 h a day), more time out (5 to 6-7 h) |
| `hh115` | 2011-06-15 to 2012-04-29 | from 2012-04-14 (the last week): 3.9 h more out, 2.5 h less sleep |
| `hh120` | 2012-01-28 to 2012-03-31 | from 2012-03-05: longer meals (0.4 to 1.6 h a day), more kitchen time, later wake-up |
| `tm010` | 2019-03-27 to 2019-05-26 | guests from 2019-04-18 for about two weeks; from 2019-05-03 more time out (4.3 to 5.9 h a day) |
