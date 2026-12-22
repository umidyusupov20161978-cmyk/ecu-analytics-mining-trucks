# ECM analytics for mining dump trucks

Code for the paper *Machine Learning-Based Fuel Anomaly Detection and Alarm Rationalisation Using Electronic Control
Module Data of Mining Dump Trucks* (ICAIIT, Vol. 15, Issue 2). Version used in the paper: **v1.1.0**.

The package turns Caterpillar ECM exports into structured data and applies three methods:

| Module | What it does |
|---|---|
| `parse_psr.py` | Parses Cat Electronic Technician Product Status Reports into one row per logged code |
| `parse_minestar.py` | Parses MineStar Health Event Detail and Truck Payload reports (events, haul cycles) |
| `alarm_rationalisation.py` | Raw stream, delay-timer suppression and the proposed episode-based rationalisation, with ISA-18.2 style KPIs; common-cause grouping of status-report codes |
| `fuel_model.py` | Compares seven regressors for fuel per haul cycle (repeated 10-fold CV, validation inside the training period for model selection, and a final chronological test) and flags anomalous cycles with a robust residual score |
| `crosscheck.py` | Compares flagged haul cycles with MineStar Health events logged during the same cycles |
| `synthetic_sample.py` | Writes a small synthetic dataset with the same schema, so the pipeline runs without the confidential exports |
| `injection_test.py` | Validates the anomaly detectors by injecting known excess-fuel faults into real cycles. Main protocol `chrono`: models, residual median/MAD and thresholds are fitted on the first 70% of cycles and faults are injected only into the last 30%; `validation` repeats this inside the training period (fit on its first 70%, inject into the rest) and is used to select the detector; `cv` is an exploratory protocol with random folds |
| `figures.py` | Produces the paper figures at 300 dpi |

## Run

```bash
pip install -r requirements.txt      # plus poppler-utils for pdftotext
mkdir data_pdf && cp /path/to/exports/*.pdf data_pdf/
./run_all.sh
```

Results (CSV, JSON, PNG) are written to `results/`. A full run takes about fifteen minutes on a laptop.

### Run on the synthetic sample (no confidential data needed)

```bash
pip install -r requirements.txt
./run_sample.sh                      # writes data_sample/*.csv and results_sample/
```

The sample values are generated, so the numbers differ from the paper; the sample only shows the data
format and that every step runs.

## Software versions and settings

Python 3.13, scikit-learn 1.10.0, pandas 3.0.5, NumPy 2.5.3, matplotlib 3.11.2; random seed 42 everywhere.
Hyperparameters are fixed in `fuel_model.models()` and were not tuned. The 726 cycles have no missing values;
the scripts stop with an error if any are present. Inputs of the linear, ridge, k-NN and MLP models are
standardised inside a pipeline, so the scaler is fitted on training data only.

## Data schema

`cycles.csv`, one row per haul cycle (MineStar Truck Payload report). All variables are known only when the
cycle ends, so the fuel detector runs after each completed cycle.

| Column | Unit | Meaning |
|---|---|---|
| time | timestamp | start of the cycle |
| smh | h | service meter hours |
| payload_t | t | payload |
| empty_travel_min, loaded_travel_min | min | travel time empty / loaded |
| empty_dist_km, loaded_dist_km, total_dist_km | km | distance empty / loaded / total |
| empty_stop_min, load_min, load_stop_min | min | stop time empty, loading time, stop time at loader |
| cycle_min | min | cycle duration |
| passes | - | loader passes |
| shift_count | - | transmission shifts |
| fuel_l | L | fuel used in the cycle (target) |

`events.csv`, one row per logged event (MineStar Health Event Detail report): `time`, `smh`, `code`
(code with level in brackets for VIMS events), `description`, `system_code` (for example `MID 116 - CID 796 - FMI 5`
or `MID 50952 - EID 888`), `level` (1 to 3).

`codes.csv`, one row per code of a Cat ET Product Status Report: `truck`, `module`, `kind` (D diagnostic,
E event), `code`, `description`, `occurrences`, `first_h`, `last_h` (module hours of first and last occurrence),
`clock_h` (diagnostic clock of the module).

## Definitions used in the paper

* Rate per 1000 h, Eq. 1: every code is divided by the diagnostic clock of the module that logged it.
* Episode rate, Eq. 3: `m / max(t_e - t_s, 1 min)` in events per hour for `m >= 2`, and 0 for a single event.
* Observed cycles are flagged two-sided, `|z| > 3.5`; in the injection test one-sided, `z > 3.5`, because only excess fuel is injected.
* `alarm_kpis.json` reports coverage per source and per code, the level 3 sources whose first level 3 event was not shown, and the level 3 codes that were never shown separately.

## Data

The original ECM exports belong to the mine operator and are not included. They are available from the
authors on reasonable request with the operator's permission. The parsers expect the standard PDF exports
of Cat Electronic Technician 2023C and MineStar Health Technician Toolbox. `data_sample/` holds a synthetic
dataset with the same schema.

## License

MIT
