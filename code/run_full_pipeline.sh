#!/bin/bash
# Runs every step of the study in order (see README.md, "Reproducing the results").
#
# Steps whose outputs already exist are skipped by the scripts themselves: parsing, row sampling, the cross-home
# activity models and the per-home labelling. To recompute them, delete their outputs first:
#   processed_data/parsed_trajectories  processed_data/har_training_rows  trained_models/har_*
#   processed_data/har_scores_per_home
# Logs go to results/logs/.
set -e
cd "$(dirname "$0")"
PY=${PYTHON:-python3}
L=results/logs
mkdir -p $L

# 1. data preparation
$PY data_processing/parse_raw_trajectories.py            > $L/parse_raw_trajectories.txt 2>&1
$PY data_processing/sample_har_training_rows.py          > $L/sample_har_training_rows.txt 2>&1
$PY data_processing/build_daily_features.py oracle       > $L/build_daily_features_oracle.txt 2>&1

# 2. activity recognition: cross-home models, then per-home fine-tuning and labelling in three parallel workers
$PY modeling/train_cross_home_har.py                     > $L/train_cross_home_har.txt 2>&1
pids=()
for w in 0 1 2; do
  $PY modeling/personalize_har_and_label_minutes.py $w 3 --threads 3 > $L/personalize_har_worker$w.txt 2>&1 &
  pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
$PY data_processing/build_daily_features.py har          > $L/build_daily_features_har.txt 2>&1

# 3. day-state model and routine-shift detection
$PY modeling/train_day_state_model_and_detect_shifts.py --source oracle > $L/day_state_oracle.txt 2>&1
$PY modeling/train_day_state_model_and_detect_shifts.py --source har    > $L/day_state_har.txt 2>&1
$PY modeling/detect_shifts_in_real_homes.py har          > $L/real_homes_har.txt 2>&1
$PY modeling/detect_shifts_in_real_homes.py detect       > $L/real_homes_detection.txt 2>&1

# 4. analysis and figures
$PY analysis/sensitivity_analysis.py baseline_length     > $L/sensitivity_baseline_length.txt 2>&1
$PY analysis/sensitivity_analysis.py persistence         > $L/sensitivity_persistence.txt 2>&1
$PY analysis/sensitivity_analysis.py shift_magnitude     > $L/sensitivity_shift_magnitude.txt 2>&1
$PY analysis/feature_importance.py                       > $L/feature_importance.txt 2>&1
$PY analysis/feature_importance.py --occlude             > $L/feature_importance_occlusion.txt 2>&1
$PY analysis/plot_feature_importance.py
$PY analysis/plot_day_state_confusion_matrix.py
$PY analysis/plot_real_home_detection.py
$PY analysis/summarize_results.py
