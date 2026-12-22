#!/usr/bin/env bash
# Run the analysis steps on the synthetic sample dataset (no confidential data needed).
set -euo pipefail
mkdir -p data_sample results_sample
python -m ecu_analytics.synthetic_sample data_sample
python -m ecu_analytics.alarm_rationalisation data_sample/events.csv data_sample/codes.csv results_sample
python -m ecu_analytics.fuel_model data_sample/cycles.csv results_sample
python -m ecu_analytics.crosscheck data_sample/cycles.csv results_sample/fuel_anomalies.csv data_sample/events.csv results_sample
python -m ecu_analytics.injection_test data_sample/cycles.csv results_sample validation chrono
