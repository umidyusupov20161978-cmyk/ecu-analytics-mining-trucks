# ECM analytics for mining dump trucks

Code for the paper *Machine Learning and Alarm Rationalisation for Anomaly Detection in Mining Dump Trucks
Using Electronic Control Module Data from the Muruntau Open Pit* (ICAIIT, Vol. 15, Issue 2).

The package turns Caterpillar ECM exports into structured data and applies three methods:

| Module | What it does |
|---|---|
| `parse_psr.py` | Parses Cat Electronic Technician Product Status Reports into one row per logged code |
| `parse_minestar.py` | Parses MineStar Health Event Detail and Truck Payload reports (events, haul cycles) |
| `alarm_rationalisation.py` | Raw stream, delay-timer suppression and the proposed episode-based rationalisation, with ISA-18.2 style KPIs; common-cause grouping of status-report codes |
| `fuel_model.py` | Compares seven regressors for fuel per haul cycle (repeated 10-fold CV and a chronological split) and flags anomalous cycles with a robust residual score |
| `injection_test.py` | Validates the anomaly detectors by injecting known excess-fuel faults into real cycles. Main protocol `chrono`: models, residual median/MAD and thresholds are fitted on the first 70% of cycles and faults are injected only into the last 30%; `cv` is an exploratory protocol with random folds |
| `figures.py` | Produces the paper figures at 300 dpi |

## Run

```bash
pip install -r requirements.txt      # plus poppler-utils for pdftotext
mkdir data_pdf && cp /path/to/exports/*.pdf data_pdf/
./run_all.sh
```

Results (CSV, JSON, PNG) are written to `results/`. A full run takes about five minutes on a laptop.

## Definitions used in the paper

* Rate per 1000 h, Eq. 1: every code is divided by the diagnostic clock of the module that logged it.
* Episode rate, Eq. 3: `m / max(t_e - t_s, 1 min)` in events per hour for `m >= 2`, and 0 for a single event.
* Observed cycles are flagged two-sided, `|z| > 3.5`; in the injection test one-sided, `z > 3.5`, because only excess fuel is injected.
* `alarm_kpis.json` reports coverage per source and per code, the level 3 sources whose first level 3 event was not shown, and the level 3 codes that were never shown separately.

## Data

The original ECM exports belong to the mine operator and are not included. The parsers expect the
standard PDF exports of Cat Electronic Technician 2023C and MineStar Health Technician Toolbox.

## License

MIT
