# ICU Monitoring & Hospital Operations Dashboard

A real-time hospital operations dashboard built with Python, Streamlit, Plotly, and SQLite.

[Open the live Streamlit app](https://icu-monitoring---hospital-operations-dashboard-kvcq84wsyjcletx.streamlit.app/)

## Features

- ICU occupancy by unit and bed state
- Patient status indicators with latest vitals
- Alert monitoring by category, severity, and status
- Equipment availability across critical asset classes
- Operational KPIs for staffing, wait pressure, transfers, labs, admissions, and discharges
- Predictive occupancy trend using recent SQL-backed telemetry
- Simulated live refresh backed by a local SQLite database

## Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```

The app creates `data/hospital_ops.db` on first launch using `sql/schema.sql`.

## Data Model

The SQLite database contains:

- `icu_capacity`
- `patients`
- `bed_status`
- `vitals`
- `alerts`
- `equipment`
- `ops_metrics`
- `runtime_state`

Replace the seed and snapshot functions in `app.py` with ETL jobs, HL7/FHIR ingestion, or direct warehouse queries when connecting real data.
