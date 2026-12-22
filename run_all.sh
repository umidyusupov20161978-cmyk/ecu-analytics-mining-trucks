#!/usr/bin/env bash
# Reproduce all results and figures. Put the original PDF exports into data_pdf/ first.
set -euo pipefail
mkdir -p data_raw results
for f in data_pdf/*.pdf; do pdftotext -layout "$f" "data_raw/$(basename "${f%.pdf}").txt"; done
python -m ecu_analytics.parse_psr results/codes.csv data_raw/*PSRPT*.txt
python -m ecu_analytics.parse_minestar data_raw/EventDetail*.txt data_raw/TruckPayload*.txt results/events.csv results/cycles.csv
python -m ecu_analytics.alarm_rationalisation results/events.csv results/codes.csv results
python -m ecu_analytics.fuel_model results/cycles.csv results
python -m ecu_analytics.crosscheck results/cycles.csv results/fuel_anomalies.csv results/events.csv results
python -m ecu_analytics.injection_test results/cycles.csv results
python -m ecu_analytics.figures results
