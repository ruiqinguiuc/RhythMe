# Routine-shift detection from in-home motion sensors

This folder contains the data, code, trained models and results of a study that detects **persistent changes in a
person's daily routine** from passive infrared (PIR) motion sensors in the home, and separates them from normal
day-to-day variability and from short disturbances (a visitor, a trip, a cold).

The study uses 1,000 simulated one-year trajectories of 50 homes (700 original + 300 added) and four real homes.
All results on the simulated data are for **held-out homes** (5-fold cross-validation by household).

| Step | Result on held-out homes |
|---|---|
| Activity recognition, cross-home model | 95.0 % of minutes correct (macro-F1 86.6) |
| Activity recognition, with one labelled baseline trajectory of the home | 99.2 % (macro-F1 97.5) |
| Day state: normal / persistent shift / temporary disturbance | 88.1 % of 337,000 days (macro-F1 0.773) |
| Trajectories with a persistent shift that are detected | 85.4 % of 852, with 5 % of the baseline trajectories flagged |
| Error of the estimated first day of the shift | median 4 days, 62.8 % within 7 days |
| Main behaviour change named correctly | 80.4 % of the detected shifts |

## How it works

```
PIR events ──► activity and zone of every minute ──► 109 routine features per day ──► z-scores against the
               (HAR: LightGBM on burst-context        (durations, counts, clock          person's own first 28 days
               features, fine-tuned per home)         times, zones)                            │
                                                                                                ▼
   persistent shift? first day? which behaviour? ◄── P(shift) above a threshold on ◄── day-state model: normal /
                                                      7 consecutive days                persistent shift / temporary
```

1. **Activity recognition (HAR).** Sensor events are grouped into bursts. A LightGBM model labels every minute with one
   of 16 activities and one of 6 zones from the bursts around it. The model is trained on other homes and then
   fine-tuned on one labelled baseline trajectory of the home. An auxiliary model separates naps from other rest.
2. **Daily routine features.** Each day (04:00 to 04:00) is summarised by 109 features of the activity timeline.
3. **Personal baseline.** Every feature is z-scored against the same person's first 28 days.
4. **Day-state model.** LightGBM on window summaries of the z-scores (the day, 7 / 14 / 28 days before and after it,
   and the whole record) classifies every day as normal, persistent shift or temporary disturbance. This main model is
   retrospective: it labels a record in hindsight. A causal variant (past days only) is used for the alarm-delay analysis.
5. **Trajectory-level results.** A trajectory is flagged when P(shift) exceeds a threshold on 7 consecutive days. The
   threshold is set so that 5 % of the baseline trajectories are flagged. The first day of the shift is the start of
   that run, and the main behaviour change is read from the mean z-scores of the shift days.

## Folder layout

```
code/
├── README.md
├── requirements.txt
├── run_full_pipeline.sh        all steps in order
├── raw_data/
│   ├── synthetic_original_700/     50 homes x 14 trajectories (CSV) and one floorplan per home
│   ├── synthetic_added_300/        50 homes x 6 trajectories (CSV)
│   └── real_homes/                 4 annotated CASAS homes (CSV)
├── processed_data/
│   ├── parsed_trajectories/        the CSVs of each synthetic trajectory as compact arrays
│   ├── har_training_rows/          2,500 sampled minutes per trajectory: features and labels
│   ├── har_minute_predictions/     predicted activity, zone and rest type of every minute
│   ├── har_scores_per_home/        confusion matrices of the activity models, per home
│   ├── daily_features/             109 daily features (two timelines), day labels, behaviour indices
│   ├── day_state_probabilities/    out-of-fold day-state probabilities of every model variant
│   ├── real_homes/                 minute labels and predicted timelines of the real homes
│   ├── cohort_normalization_*.npz  cohort statistics of the normalisation (used to score a new home)
│   └── detected_onsets_*.npz       estimated and true first shift day of every trajectory
├── common/                     paths, constants, cross-validation folds
├── data_processing/            raw events -> per-minute features and labels -> daily features
├── modeling/                   activity recognition, day-state model, shift detection
├── analysis/                   result digest, sensitivity analyses, feature importance, figures
├── trained_models/             LightGBM models (text format), five folds each
├── results/                    result files (JSON) and the digest (summary.txt)
└── figures/
```

Two timelines are used throughout and appear in file names: `har` is the timeline predicted from the sensors (the
reported setting), `oracle` is the ground-truth activity timeline (a reference for what perfect activity recognition
would give).

## Data

### Synthetic trajectories (`raw_data/synthetic_*`)

50 virtual homes with 5 to 8 PIR sensors in four rooms (bathroom, bedroom, kitchen / dining, living / work). Each home
has 20 trajectories of 365 days. A trajectory folder `<home>/<trajectory>/` holds three CSV files:

| File | One row is | Columns |
|---|---|---|
| `sensor_events.csv` | a state change of one sensor | `timestamp`, `sensor_id`, `value` (`ON` / `OFF`) |
| `activity_intervals.csv` | one activity (ground truth) | `day`, `act` (19 labels), `loc` (6 zones), `start`, `end` |
| `shift_labels.csv` | one day | `label` (`normal` / `shift` / `temporary`), `s_shift`, `s_temp` (strength of the change), `start`, `end` |

| Trajectories | Count | Content |
|---|---|---|
| `00_baseline` | 50 | routine with normal variability only |
| `01_baseline` | 50 | routine with temporary disturbances |
| `02` to `05` | 200 | a persistent lifestyle change (e.g. retirement, new dog walks, moving rooms) |
| `06` to `13` | 400 | a health or medication scenario; 48 of them contain temporary changes only |
| `14` to `19` (`*_temp_mix`, the added set) | 300 | 4 to 5 short disturbances (visitor, travel, cold, bad weather, clock change; 2 to 10 days each), then one persistent lifestyle change |

In total 852 trajectories contain a persistent shift and 148 do not. More detail is in
[raw_data/README.md](raw_data/README.md).

**Size.** The raw CSV files of the synthetic trajectories take about 11 GB on disk. Git stores them compressed, so a
full clone of the repository downloads about 1.8 GB and then takes about 14 GB on disk. Everything after the first
step runs without these files: `processed_data/parsed_trajectories/` holds the same events, activity intervals and
day labels in compact form, and the code takes the list of trajectories from there when the raw folders are absent.
To clone the repository without them (about 1 GB of download, 2.3 GB on disk):

```bash
git clone --filter=blob:none --sparse https://github.com/ruiqinguiuc/RhythMe.git
cd RhythMe
git sparse-checkout set --no-cone '/*' '!/code/raw_data/synthetic_original_700/*/*/' '!/code/raw_data/synthetic_added_300/'
```

### Real homes (`raw_data/real_homes`)

Four single-resident homes of the CASAS smart-home project (`hh113`, `hh115`, `hh120`, `tm010`) with annotated
activities. Each has a reported change in routine. Only motion events of sensors in the four rooms are used; door
and entry-way sensors are dropped. CASAS activities are mapped to the activity labels of the synthetic data
(`data_processing/real_home_loader.py`).

### Processed data

| Folder / file | Written by | Content |
|---|---|---|
| `parsed_trajectories/<home>__<trajectory>.npz` | `parse_raw_trajectories.py` | events, activity intervals and day labels as arrays |
| `har_training_rows/<home>__<trajectory>.npz` | `sample_har_training_rows.py` | `X` (251 features; the models use the 146 room-level columns `zone_cols`), `y` activity, `yz` zone, `y19` raw label |
| `har_minute_predictions/<home>__<trajectory>.npz` | `personalize_har_and_label_minutes.py` | `act_p`, `zone_p`, `nap_p` for every minute |
| `har_scores_per_home/<home>.npz` | same | confusion matrices per trajectory |
| `daily_features/<home>__<trajectory>.npz` | `build_daily_features.py` | `X_oracle`, `X_har` (day x 109), `label`, `s_shift`, `s_temp`, `B_gt` (six behaviour indices) |
| `day_state_probabilities/*.npy` | `train_day_state_model_and_detect_shifts.py`, `sensitivity_analysis.py` | P[trajectory, day, 3]: main model (`har`, `oracle`), causal model, baselines of 7 / 14 / 42 days |
| `real_homes/<home>.npz` | `detect_shifts_in_real_homes.py har` | annotated labels and predicted timelines per minute |

Trajectories are always ordered as in `common.paths_and_constants.all_runs()` (homes sorted by name, then
trajectories sorted by name).

## Code

Scripts are run from this folder (`code/`), for example `python modeling/train_cross_home_har.py`. "Module" files are
imported by the scripts and are not run on their own.

### `common/`

| File | Kind | Purpose |
|---|---|---|
| `paths_and_constants.py` | module | folder layout, 28-day baseline, floorplan presets, sensor-to-room map, activity vocabulary, trajectory names |
| `household_folds.py` | module | the five cross-validation folds (each holds out one home of every floorplan preset) |

### `data_processing/`

| File | Kind | Purpose |
|---|---|---|
| `parse_raw_trajectories.py` | script | CSV files of every trajectory -> `processed_data/parsed_trajectories`; `load_raw` reads one trajectory |
| `sample_har_training_rows.py` | script | samples 2,500 minutes per trajectory with features and labels for the cross-home activity models |
| `build_daily_features.py` | script | daily features and day labels; `oracle` (ground-truth timeline) or `har` (predicted timeline) |
| `sensor_minute_features.py` | module | bursts of sensor events and the burst-context features of a minute |
| `activity_labels.py` | module | the 16-class label scheme, per-minute ground-truth labels, confusion-matrix scores |
| `day_windows.py` | module | 04:00-to-04:00 day windows and the label of every window |
| `daily_routine_features.py` | module | the 109 daily routine features and the six behaviour indices |
| `real_home_loader.py` | module | reads a CASAS home into the format of the synthetic data |

### `modeling/`

| File | Kind | Purpose |
|---|---|---|
| `train_cross_home_har.py` | script | cross-home activity, zone and rest-type models, 5 folds by household |
| `personalize_har_and_label_minutes.py` | script | fine-tunes the models on one baseline trajectory of each home and labels every minute |
| `train_day_state_model_and_detect_shifts.py` | script | trains the main day-state model and evaluates day state, detection, onset and behaviour |
| `detect_shifts_in_real_homes.py` | script | activity timelines of the real homes (`har`) and shift detection on them (`detect`) |
| `har_fine_tuning.py` | module | continued boosting of a cross-home model on a home's labelled minutes |
| `personal_baseline_normalization.py` | module | z-scores against the person's own baseline days |
| `daily_feature_dataset.py` | module | loads the daily features of all trajectories; ground truth of the behaviour change |
| `rolling_stats_and_changepoint.py` | module | rolling means and medians, offline single change-point |
| `day_state_model.py` | module | window features, LightGBM day-state model (retrospective and causal), day metrics |
| `shift_onset_and_behaviour.py` | module | detection rule, onset estimate, behaviour change, scenario type |

### `analysis/`

| File | Kind | Purpose |
|---|---|---|
| `summarize_results.py` | script | digest of all results -> `results/summary.json`, `results/summary.txt` |
| `sensitivity_analysis.py` | script | baseline length, persistence threshold, size of the change |
| `feature_importance.py` | script | SHAP importance of the daily features for the shift output, by feature and by dimension |
| `plot_feature_importance.py` | script | -> `figures/feature_importance.png` |
| `plot_day_state_confusion_matrix.py` | script | -> `figures/day_state_confusion_matrix.png` |
| `plot_real_home_detection.py` | script | -> `figures/real_home_detection.png` |

## Reproducing the results

Python 3.13 with the packages in `requirements.txt` (`pip install -r requirements.txt`).

```bash
# 1. data preparation
python data_processing/parse_raw_trajectories.py          # needs raw_data/synthetic_*
python data_processing/sample_har_training_rows.py
python data_processing/build_daily_features.py oracle

# 2. activity recognition
python modeling/train_cross_home_har.py                    # about 45 min
for w in 0 1 2; do python modeling/personalize_har_and_label_minutes.py $w 3 --threads 3 & done; wait   # about 2 h
python data_processing/build_daily_features.py har

# 3. day-state model and routine-shift detection
python modeling/train_day_state_model_and_detect_shifts.py --source oracle    # about 9 min
python modeling/train_day_state_model_and_detect_shifts.py --source har       # about 9 min
python modeling/detect_shifts_in_real_homes.py har         # about 13 min
python modeling/detect_shifts_in_real_homes.py detect

# 4. analysis
python analysis/summarize_results.py
python analysis/sensitivity_analysis.py baseline_length    # about 25 min (retrains three models)
python analysis/sensitivity_analysis.py persistence
python analysis/sensitivity_analysis.py shift_magnitude
python analysis/feature_importance.py                      # about 3 min
python analysis/feature_importance.py --occlude            # about 8 min
python analysis/plot_feature_importance.py
python analysis/plot_day_state_confusion_matrix.py
python analysis/plot_real_home_detection.py
```

`run_full_pipeline.sh` runs the same commands. Times are for an 8-core laptop with 16 GB of memory.

**Stored outputs are reused.** The repository ships the processed data and the trained models, and four steps skip
work whose output file already exists: parsing, row sampling, the cross-home activity models, and the per-home
labelling. The sensitivity analysis likewise reuses the probability files of its retrained variants. To recompute a
step, delete its outputs first, for example `trained_models/har_*` for the cross-home models, or
`processed_data/har_scores_per_home/` for the per-home labelling. All other steps overwrite their outputs.

**How exactly a re-run reproduces the stored files.** All random seeds are fixed. On the machine of the study a
re-run reproduced the stored files exactly for the data preparation (three trajectories checked), the cross-home
activity models (one fold checked), the per-home labelling (one home checked), the day-state model on predicted
activities with all results derived from it, the sensitivity analyses and the feature importance. On another machine
or with other library versions the last digits can differ, because LightGBM's training depends on the number of
threads and on the build.

The real-home step (`detect_shifts_in_real_homes.py har`) is the exception: a re-run on the same machine did not
reproduce its stored files exactly. The cause was not pinned down. The fine-tuning sets of this step are small
(28 days of one home), and the fine-tuned models change with the histogram method that LightGBM chooses
automatically. The re-run changed activity accuracy by at most 0.1 points and the daily P(shift) by up to 0.16. The
decisions for the four homes and their alarm dates stayed the same; the estimated onset of hh113 moved from
2011-08-02 to 2011-08-04. The stored files are those of the original run.

## Results

All numbers are in `results/`; `results/summary.txt` is a readable digest.

### Activity recognition (`results/har_cross_home.json`, `processed_data/har_scores_per_home`)

| Model | Scored on | Activity top-1 / macro-F1 | Zone top-1 / macro-F1 |
|---|---|---|---|
| Cross-home | sampled minutes of held-out homes | 94.99 % / 86.61 | 97.82 % / 90.42 |
| Fine-tuned on one baseline trajectory of the home | every labelled minute of the 1,000 trajectories (514 million) | 99.23 % / 97.52 | 99.55 % / 98.41 |

No trajectory is labelled by a model that saw its own labels: the baseline `00_baseline` personalises the model for
all other trajectories of the home, and `01_baseline` for `00_baseline`.

### Day state (`results/routine_shift_har.json`)

337,000 scored days (the days after the 28-day baseline), accuracy 88.1 %, macro-F1 0.773.

| True state | Days | Recall | Precision | F1 |
|---|---|---|---|---|
| Normal | 164,724 | 93.0 % | 85.1 % | 0.889 |
| Persistent shift | 160,777 | 86.5 % | 92.2 % | 0.893 |
| Temporary disturbance | 11,499 | 41.2 % | 77.0 % | 0.537 |

![Day-state confusion matrix](figures/day_state_confusion_matrix.png)

Temporary days are the hard class. Recall depends on the length of the episode: 34 % for 1 to 3 days, 45 % for
4 to 7 days, 74 % for 8 to 14 days, and 1 % for episodes longer than 30 days, which the model reads as persistent.
With the ground-truth activity timeline the accuracy is 91.1 %.

### Persistent shifts (`results/routine_shift_har.json`, key `o2`)

| Measure | All | Original 700 | Added 300 |
|---|---|---|---|
| Trajectories with a persistent shift | 852 | 552 | 300 |
| Detected | 85.4 % | 81.3 % | 93.0 % |
| Onset error, median | 4 days | 7 days | 2 days |
| Onset within 7 days of the truth | 62.8 % | 51.4 % | 81.0 % |

- Without a shift: 5 % of the 100 baseline trajectories are flagged (this is how the threshold, 0.928, is set), and
  8.3 % of the 48 trajectories that contain temporary changes only.
- The main behaviour change (one of six, or none of them) is correct for 80.4 % of the detected shifts; the scenario
  type (42 types) is the top guess for 72.8 % and among the top three for 87.9 %.
- With the ground-truth activity timeline 90.4 % of the shifts are detected and the median onset error is 3 days.

### Sensitivity (`results/sensitivity_*.json`)

**Length of the personal baseline.** The model is retrained for each length; all variants are scored on the same
days (day 42 onwards).

| Baseline | Day accuracy | Macro-F1 | Shifts detected | Onset error, median | Behaviour correct |
|---|---|---|---|---|---|
| 7 days | 84.6 % | 0.728 | 78.9 % | 5 days | 58.9 % |
| 14 days | 86.3 % | 0.751 | 85.1 % | 4 days | 70.2 % |
| 28 days | 87.6 % | 0.770 | 85.4 % | 4 days | 80.4 % |
| 42 days | 88.1 % | 0.776 | 87.8 % | 3 days | 81.3 % |

**Size of the change.** The 852 shift trajectories are split into thirds by the size of the true change (mean of the
five largest feature shifts, in baseline standard deviations; trajectories without a shift have a median of 0.42).

| Group | Size of the change | Detected | Shift days recognised | Onset error, median |
|---|---|---|---|---|
| Mild | 0.30 to 1.12 SD | 64.8 % | 69.9 % | 14 days |
| Moderate | 1.12 to 2.20 SD | 95.8 % | 94.1 % | 3 days |
| Severe | above 2.20 SD | 95.8 % | 96.3 % | 1.5 days |

Detection drops only for the weakest changes: 27 % of the weakest tenth (below 0.59 SD) is detected, 72 % of the
second tenth, and 87 % or more above 0.82 SD.

**Persistence threshold** (days in a row above the threshold; no retraining).

| k | Detected, threshold recalibrated | Detected, threshold kept at 0.928 | No-shift trajectories flagged, threshold kept | Causal model: median delay of the alarm |
|---|---|---|---|---|
| 3 days | 85.8 % | 88.1 % | 12.2 % | 24 days |
| 7 days | 85.4 % | 85.4 % | 6.1 % | 25 days |
| 14 days | 84.2 % | 82.4 % | 4.1 % | 29 days |
| 28 days | 83.1 % | 80.4 % | 2.0 % | 41 days |

The causal model sees past days only (day accuracy 82.1 %). Its alarm delay is the price of waiting for evidence;
the retrospective model has no such delay because it reads the whole record.

### Feature importance (`results/feature_importance*.json`)

Share of the total importance (mean absolute SHAP value of the shift output on 67,400 held-out days):

| Dimension | Features | Share | Share per feature | Shifts detected without it |
|---|---|---|---|---|
| Duration | 51 | 47 % | 0.91 % | 69.2 % |
| Frequency | 33 | 31 % | 0.93 % | 73.6 % |
| Spatial pattern | 11 | 11 % | 0.96 % | 81.1 % |
| Timing | 8 | 8 % | 0.97 % | 83.7 % |
| Transition | 6 | 4 % | 0.70 % | 85.0 % |

The last column holds the features of one dimension at the person's baseline and repeats the detection without
retraining (85.4 % with all features). The most important single features are outings per day (4.4 %), working
duration (2.9 %) and bedtime (1.8 %).

![Feature importance](figures/feature_importance.png)

### Real homes (`results/real_homes_*.json`)

The pipeline trained on the synthetic homes is applied to the four real homes. The baseline is the first 28 occupied
days; days on which the home is empty are taken out of the day sequence. The activity model is fine-tuned on the
annotated minutes of the baseline, as in the synthetic study.

| Home | Record | Activity top-1 after the baseline: cross-home -> fine-tuned | Reported change | Result |
|---|---|---|---|---|
| hh120 | 2012-01-28 to 2012-03-31 | 51.7 % -> 88.4 % | 2012-03-05 | detected: onset 2012-03-01, alarm 2012-03-11 |
| hh113 | 2011-06-15 to 2012-11-05 | 40.4 % -> 84.9 % | 2011-08-01 | detected: onset 2011-08-02, alarm 2011-08-17 |
| hh115 | 2011-06-15 to 2012-04-29 | 44.6 % -> 85.5 % | 2012-04-14 | false alarm: flagged on 2012-03-23, three weeks before the change, on a slow drift |
| tm010 | 2019-03-27 to 2019-05-26 | 47.2 % -> 90.7 % | guests from 2019-04-18, more time out from 2019-05-03 | not detected (detected with the annotated activities: onset 2019-05-08) |

![Daily probability of a persistent shift in the four real homes](figures/real_home_detection.png)

## Notes and limitations

- **Simulated data.** The headline results come from simulated trajectories. The real-home test covers four homes
  and gives two correct detections, one false alarm and one miss.
- **Transfer to real homes needs labels.** The activity model trained on synthetic homes reaches 40 to 52 % on the
  real homes without adaptation and 85 to 91 % after fine-tuning on one annotated month.
- **Retrospective model.** The main day-state model uses days after the one it labels and the whole record, so its
  estimates for a day can change as the record grows. For the real homes the estimated onset, and for hh115 the alarm
  date, move with the length of the record (variants `before_reported_change`, `hh113_first365` and `empty_days_kept`
  in `results/real_homes_detection.json`).
- **Temporary disturbances.** 41 % of temporary days are recognised; the rest are mostly read as normal days.
- **Settings selected earlier.** The model settings (fine-tuning recipe; 600 boosting rounds and 31 leaves for the
  day-state model) were selected in an earlier round of the study on the original 700 trajectories and are fixed
  here. The code of that selection is not part of this repository.
- **Feature set.** The daily features cover timing, duration, frequency, transitions and spatial pattern. There are
  no features of regularity (variability across several days).

## Data sources

- The synthetic trajectories are the RhythMe synthetic activity and PIR dataset (the original 700 trajectories and
  the 300 added ones). Sensor events were simulated on AgentSense virtual floorplans.
- The real homes are datasets of the CASAS smart-home project, Washington State University
  (D. J. Cook, A. S. Crandall, B. L. Thomas, N. C. Krishnan, "CASAS: A Smart Home in a Box", *Computer* 46(7), 2013).
  Please cite CASAS when using these files.
