CREATE TABLE IF NOT EXISTS icu_capacity (
    unit TEXT PRIMARY KEY,
    total_beds INTEGER NOT NULL CHECK (total_beds > 0)
);

CREATE TABLE IF NOT EXISTS patients (
    patient_id TEXT PRIMARY KEY,
    mrn TEXT NOT NULL UNIQUE,
    patient_name TEXT NOT NULL,
    age INTEGER NOT NULL,
    sex TEXT NOT NULL,
    unit TEXT NOT NULL REFERENCES icu_capacity(unit),
    bed TEXT NOT NULL,
    attending TEXT NOT NULL,
    admitted_at TEXT NOT NULL,
    diagnosis TEXT NOT NULL,
    status TEXT NOT NULL,
    acuity INTEGER NOT NULL CHECK (acuity BETWEEN 1 AND 5),
    ventilated INTEGER NOT NULL CHECK (ventilated IN (0, 1)),
    isolation INTEGER NOT NULL CHECK (isolation IN (0, 1)),
    discharge_probability REAL NOT NULL CHECK (discharge_probability BETWEEN 0 AND 1)
);

CREATE TABLE IF NOT EXISTS bed_status (
    unit TEXT NOT NULL REFERENCES icu_capacity(unit),
    bed TEXT NOT NULL,
    status TEXT NOT NULL,
    patient_id TEXT REFERENCES patients(patient_id),
    updated_at TEXT NOT NULL,
    PRIMARY KEY (unit, bed)
);

CREATE TABLE IF NOT EXISTS vitals (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT NOT NULL REFERENCES patients(patient_id),
    recorded_at TEXT NOT NULL,
    heart_rate INTEGER NOT NULL,
    spo2 INTEGER NOT NULL,
    mean_arterial_pressure INTEGER NOT NULL,
    respiratory_rate INTEGER NOT NULL,
    temperature REAL NOT NULL,
    acuity_score REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    patient_id TEXT REFERENCES patients(patient_id),
    unit TEXT NOT NULL REFERENCES icu_capacity(unit),
    category TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL,
    acknowledged_at TEXT,
    status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS equipment (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    category TEXT NOT NULL,
    unit TEXT NOT NULL REFERENCES icu_capacity(unit),
    asset_tag TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL,
    last_service_at TEXT NOT NULL,
    next_service_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS ops_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at TEXT NOT NULL,
    unit TEXT NOT NULL REFERENCES icu_capacity(unit),
    occupied_beds INTEGER NOT NULL,
    staff_on_shift INTEGER NOT NULL,
    staff_required INTEGER NOT NULL,
    admissions INTEGER NOT NULL,
    discharges INTEGER NOT NULL,
    transfer_requests INTEGER NOT NULL,
    avg_wait_minutes INTEGER NOT NULL,
    lab_turnaround_minutes INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_state (
    state_key TEXT PRIMARY KEY,
    state_value TEXT NOT NULL
);
