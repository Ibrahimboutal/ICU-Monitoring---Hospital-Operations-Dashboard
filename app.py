from __future__ import annotations

import math
import random
import sqlite3
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


ROOT = Path(__file__).parent
DB_PATH = ROOT / "data" / "hospital_ops.db"
SCHEMA_PATH = ROOT / "sql" / "schema.sql"

UNITS = {
    "Medical ICU": 20,
    "Surgical ICU": 16,
    "Cardiac ICU": 18,
    "Neuro ICU": 14,
}

SEVERITY_ORDER = ["Critical", "High", "Medium", "Low"]
STATUS_COLORS = {
    "Critical": "#c2410c",
    "High": "#dc2626",
    "Medium": "#d97706",
    "Low": "#2563eb",
    "Stable": "#059669",
    "Guarded": "#7c3aed",
    "Improving": "#0f766e",
    "Available": "#059669",
    "In Use": "#2563eb",
    "Cleaning": "#d97706",
    "Maintenance": "#dc2626",
    "Occupied": "#7c3aed",
}


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def execute_df(sql: str, params: tuple | list | None = None) -> pd.DataFrame:
    with connect() as conn:
        return pd.read_sql_query(sql, conn, params=params or ())


def initialize_database() -> None:
    DB_PATH.parent.mkdir(exist_ok=True)
    with connect() as conn:
        conn.executescript(SCHEMA_PATH.read_text(encoding="utf-8"))
        row_count = conn.execute("SELECT COUNT(*) FROM icu_capacity").fetchone()[0]
        if row_count == 0:
            seed_database(conn)
        elif conn.execute("SELECT COUNT(*) FROM ops_metrics").fetchone()[0] == 0:
            seed_ops_metrics(conn, random.Random(4217), datetime.now().replace(second=0, microsecond=0))
        advance_realtime_snapshot(conn)
        conn.commit()


def seed_database(conn: sqlite3.Connection) -> None:
    rng = random.Random(4217)
    now = datetime.now().replace(second=0, microsecond=0)

    first_names = [
        "Amina",
        "Daniel",
        "Elena",
        "Farah",
        "Hugo",
        "Iris",
        "Jonas",
        "Maya",
        "Nadia",
        "Omar",
        "Priya",
        "Theo",
        "Vivian",
        "Yara",
    ]
    last_names = [
        "Adams",
        "Bennett",
        "Chen",
        "Diaz",
        "Foster",
        "Grant",
        "Hassan",
        "Ivanov",
        "Khan",
        "Lopez",
        "Miller",
        "Nolan",
        "Patel",
        "Walker",
    ]
    diagnoses = [
        "Septic shock",
        "Post-operative recovery",
        "Acute respiratory failure",
        "Cardiogenic shock",
        "Intracranial hemorrhage",
        "Polytrauma",
        "Renal failure",
        "Major cardiac event",
        "Severe pneumonia",
        "Neurologic monitoring",
    ]
    attendings = [
        "Dr. Blake",
        "Dr. Carver",
        "Dr. Haddad",
        "Dr. Nguyen",
        "Dr. Ortiz",
        "Dr. Singh",
    ]

    conn.executemany(
        "INSERT INTO icu_capacity (unit, total_beds) VALUES (?, ?)",
        [(unit, beds) for unit, beds in UNITS.items()],
    )

    patient_counter = 1000
    patient_rows = []
    bed_rows = []
    vitals_rows = []

    unit_target_occupancy = {
        "Medical ICU": 0.88,
        "Surgical ICU": 0.76,
        "Cardiac ICU": 0.83,
        "Neuro ICU": 0.79,
    }

    for unit, total_beds in UNITS.items():
        occupied_beds = round(total_beds * unit_target_occupancy[unit])
        occupied_positions = set(rng.sample(range(1, total_beds + 1), occupied_beds))

        for bed_number in range(1, total_beds + 1):
            bed = f"{unit.split()[0][:3].upper()}-{bed_number:02d}"
            if bed_number not in occupied_positions:
                status = rng.choices(
                    ["Available", "Cleaning", "Maintenance"],
                    weights=[0.7, 0.2, 0.1],
                )[0]
                bed_rows.append((unit, bed, status, None, iso(now - timedelta(minutes=rng.randint(5, 90)))))
                continue

            patient_counter += 1
            patient_id = f"P{patient_counter}"
            acuity = rng.choices([2, 3, 4, 5], weights=[0.15, 0.35, 0.34, 0.16])[0]
            status = rng.choices(
                ["Critical", "Guarded", "Stable", "Improving"],
                weights=[0.18, 0.34, 0.3, 0.18],
            )[0]
            if acuity >= 5:
                status = rng.choice(["Critical", "Guarded"])

            patient_rows.append(
                (
                    patient_id,
                    f"MRN{patient_counter + 70000}",
                    f"{rng.choice(first_names)} {rng.choice(last_names)}",
                    rng.randint(28, 89),
                    rng.choice(["F", "M"]),
                    unit,
                    bed,
                    rng.choice(attendings),
                    iso(now - timedelta(hours=rng.randint(2, 260))),
                    rng.choice(diagnoses),
                    status,
                    acuity,
                    1 if rng.random() < (0.25 + acuity * 0.09) else 0,
                    1 if rng.random() < 0.18 else 0,
                    round(max(0.03, min(0.92, rng.random() * (0.35 if status in ["Critical", "Guarded"] else 0.8))), 2),
                )
            )
            bed_rows.append((unit, bed, "Occupied", patient_id, iso(now - timedelta(minutes=rng.randint(1, 45)))))

            for hours_back in range(24, -1, -4):
                recorded_at = now - timedelta(hours=hours_back)
                severity_pressure = max(0, acuity - 2)
                vitals_rows.append(
                    (
                        patient_id,
                        iso(recorded_at),
                        clamp_int(rng.gauss(82 + severity_pressure * 12, 11), 48, 148),
                        clamp_int(rng.gauss(97 - severity_pressure * 2, 2.5), 84, 100),
                        clamp_int(rng.gauss(82 - severity_pressure * 4, 9), 48, 118),
                        clamp_int(rng.gauss(17 + severity_pressure * 3, 4), 8, 34),
                        round(float(np.clip(rng.gauss(37 + severity_pressure * 0.17, 0.55), 35.5, 40.5)), 1),
                        round(float(np.clip(rng.gauss(acuity * 18, 7), 12, 99)), 1),
                    )
                )

    conn.executemany(
        """
        INSERT INTO patients (
            patient_id, mrn, patient_name, age, sex, unit, bed, attending, admitted_at,
            diagnosis, status, acuity, ventilated, isolation, discharge_probability
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        patient_rows,
    )
    conn.executemany(
        "INSERT INTO bed_status (unit, bed, status, patient_id, updated_at) VALUES (?, ?, ?, ?, ?)",
        bed_rows,
    )
    conn.executemany(
        """
        INSERT INTO vitals (
            patient_id, recorded_at, heart_rate, spo2, mean_arterial_pressure,
            respiratory_rate, temperature, acuity_score
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        vitals_rows,
    )

    seed_equipment(conn, rng, now)
    seed_alerts(conn, rng, now)
    seed_ops_metrics(conn, rng, now)
    conn.execute(
        "INSERT OR REPLACE INTO runtime_state (state_key, state_value) VALUES ('last_tick', ?)",
        (iso(now),),
    )


def seed_equipment(conn: sqlite3.Connection, rng: random.Random, now: datetime) -> None:
    rows = []
    category_plan = {
        "Ventilator": 0.72,
        "Infusion Pump": 1.65,
        "Dialysis Machine": 0.18,
        "Cardiac Monitor": 1.0,
        "Transport Monitor": 0.25,
    }
    status_weights = {
        "Ventilator": [0.25, 0.58, 0.08, 0.09],
        "Infusion Pump": [0.32, 0.54, 0.08, 0.06],
        "Dialysis Machine": [0.42, 0.42, 0.1, 0.06],
        "Cardiac Monitor": [0.2, 0.68, 0.07, 0.05],
        "Transport Monitor": [0.52, 0.22, 0.16, 0.1],
    }
    statuses = ["Available", "In Use", "Cleaning", "Maintenance"]

    for unit, beds in UNITS.items():
        for category, ratio in category_plan.items():
            asset_count = max(1, round(beds * ratio))
            for asset_number in range(1, asset_count + 1):
                rows.append(
                    (
                        category,
                        unit,
                        f"{category[:3].upper()}-{unit.split()[0][:3].upper()}-{asset_number:03d}",
                        rng.choices(statuses, weights=status_weights[category])[0],
                        iso(now - timedelta(days=rng.randint(5, 180))),
                        iso(now + timedelta(days=rng.randint(7, 120))),
                    )
                )

    conn.executemany(
        """
        INSERT INTO equipment (
            category, unit, asset_tag, status, last_service_at, next_service_at
        ) VALUES (?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def seed_alerts(conn: sqlite3.Connection, rng: random.Random, now: datetime) -> None:
    patient_rows = conn.execute(
        "SELECT patient_id, unit, status, acuity, ventilated FROM patients"
    ).fetchall()
    alert_rows = []
    patient_alerts = [
        ("Vitals", "SpO2 below target range"),
        ("Vitals", "Mean arterial pressure trending down"),
        ("Medication", "Time-sensitive infusion review"),
        ("Labs", "Critical lab result pending acknowledgement"),
        ("Care Plan", "Ventilator bundle task overdue"),
        ("Infection Control", "Isolation protocol review due"),
    ]

    for row in patient_rows:
        likelihood = 0.18 + (row["acuity"] - 2) * 0.12
        if row["ventilated"]:
            likelihood += 0.08
        if rng.random() > likelihood:
            continue
        category, message = rng.choice(patient_alerts)
        severity = rng.choices(SEVERITY_ORDER, weights=[0.14, 0.3, 0.42, 0.14])[0]
        created_at = now - timedelta(minutes=rng.randint(4, 360))
        status = rng.choices(["Open", "Acknowledged", "Resolved"], weights=[0.58, 0.31, 0.11])[0]
        acknowledged_at = iso(created_at + timedelta(minutes=rng.randint(5, 50))) if status != "Open" else None
        alert_rows.append((row["patient_id"], row["unit"], category, severity, message, iso(created_at), acknowledged_at, status))

    operational_alerts = [
        (None, "Medical ICU", "Staffing", "High", "Staffing coverage below demand", 28),
        (None, "Surgical ICU", "Equipment", "Medium", "Ventilator maintenance queue rising", 54),
        (None, "Cardiac ICU", "Flow", "High", "Transfer queue exceeding target", 72),
        (None, "Neuro ICU", "Capacity", "Medium", "Cleaning turnaround delayed", 35),
    ]
    for patient_id, unit, category, severity, message, minutes_back in operational_alerts:
        alert_rows.append((patient_id, unit, category, severity, message, iso(now - timedelta(minutes=minutes_back)), None, "Open"))

    conn.executemany(
        """
        INSERT INTO alerts (
            patient_id, unit, category, severity, message, created_at, acknowledged_at, status
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        alert_rows,
    )


def seed_ops_metrics(conn: sqlite3.Connection, rng: random.Random, now: datetime) -> None:
    rows = []
    current_occupancy = {
        row["unit"]: row["occupied"]
        for row in conn.execute(
            """
            SELECT unit, SUM(CASE WHEN status = 'Occupied' THEN 1 ELSE 0 END) AS occupied
            FROM bed_status
            GROUP BY unit
            """
        ).fetchall()
    }

    for hours_back in range(36, -1, -1):
        recorded_at = now - timedelta(hours=hours_back)
        day_pressure = math.sin((36 - hours_back) / 5.3)
        for unit, beds in UNITS.items():
            occupied = int(np.clip(current_occupancy[unit] + rng.gauss(day_pressure * 1.7, 1.5), 0, beds))
            staff_required = max(4, math.ceil(occupied / 2.0))
            staff_on_shift = max(3, staff_required + rng.choice([-2, -1, 0, 0, 1]))
            occupancy_rate = occupied / beds
            rows.append(
                (
                    iso(recorded_at),
                    unit,
                    occupied,
                    staff_on_shift,
                    staff_required,
                    max(0, int(rng.gauss(1.1 + occupancy_rate, 1.1))),
                    max(0, int(rng.gauss(0.9 + (1 - occupancy_rate), 0.9))),
                    max(0, int(rng.gauss(2 + occupancy_rate * 4, 1.4))),
                    clamp_int(rng.gauss(18 + occupancy_rate * 52, 11), 6, 120),
                    clamp_int(rng.gauss(34 + occupancy_rate * 38, 8), 20, 110),
                )
            )

    conn.executemany(
        """
        INSERT INTO ops_metrics (
            recorded_at, unit, occupied_beds, staff_on_shift, staff_required,
            admissions, discharges, transfer_requests, avg_wait_minutes, lab_turnaround_minutes
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def advance_realtime_snapshot(conn: sqlite3.Connection) -> None:
    now = datetime.now().replace(second=0, microsecond=0)
    last_tick_row = conn.execute(
        "SELECT state_value FROM runtime_state WHERE state_key = 'last_tick'"
    ).fetchone()
    if last_tick_row:
        last_tick = datetime.fromisoformat(last_tick_row["state_value"])
        if now - last_tick < timedelta(seconds=25):
            return

    rng = random.Random(int(now.timestamp() // 30))
    current = conn.execute(
        """
        SELECT
            b.unit,
            c.total_beds,
            SUM(CASE WHEN b.status = 'Occupied' THEN 1 ELSE 0 END) AS occupied
        FROM bed_status b
        JOIN icu_capacity c ON c.unit = b.unit
        GROUP BY b.unit, c.total_beds
        """
    ).fetchall()

    for row in current:
        occupied = int(row["occupied"])
        beds = int(row["total_beds"])
        rate = occupied / beds
        staff_required = max(4, math.ceil(occupied / 2.0))
        staff_on_shift = max(3, staff_required + rng.choice([-2, -1, 0, 0, 0, 1]))
        conn.execute(
            """
            INSERT INTO ops_metrics (
                recorded_at, unit, occupied_beds, staff_on_shift, staff_required,
                admissions, discharges, transfer_requests, avg_wait_minutes, lab_turnaround_minutes
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                iso(now),
                row["unit"],
                occupied,
                staff_on_shift,
                staff_required,
                max(0, int(rng.gauss(0.7 + rate, 0.8))),
                max(0, int(rng.gauss(0.5 + (1 - rate), 0.7))),
                max(0, int(rng.gauss(2 + rate * 4, 1.2))),
                clamp_int(rng.gauss(18 + rate * 52, 9), 5, 130),
                clamp_int(rng.gauss(32 + rate * 40, 7), 18, 120),
            ),
        )

        if rate >= 0.9 and rng.random() < 0.18:
            conn.execute(
                """
                INSERT INTO alerts (
                    patient_id, unit, category, severity, message, created_at, acknowledged_at, status
                ) VALUES (NULL, ?, 'Capacity', 'High', 'ICU occupancy above escalation threshold', ?, NULL, 'Open')
                """,
                (row["unit"], iso(now)),
            )

    if rng.random() < 0.35:
        conn.execute(
            """
            UPDATE alerts
            SET status = 'Acknowledged', acknowledged_at = ?
            WHERE id IN (
                SELECT id
                FROM alerts
                WHERE status = 'Open'
                ORDER BY created_at
                LIMIT 1
            )
            """,
            (iso(now),),
        )

    conn.execute(
        "INSERT OR REPLACE INTO runtime_state (state_key, state_value) VALUES ('last_tick', ?)",
        (iso(now),),
    )


def iso(value: datetime) -> str:
    return value.isoformat(timespec="minutes")


def clamp_int(value: float, low: int, high: int) -> int:
    return int(max(low, min(high, round(value))))


def fetch_occupancy(selected_units: list[str]) -> pd.DataFrame:
    placeholders = ",".join("?" for _ in selected_units)
    return execute_df(
        f"""
        SELECT
            c.unit,
            c.total_beds,
            SUM(CASE WHEN b.status = 'Occupied' THEN 1 ELSE 0 END) AS occupied,
            SUM(CASE WHEN b.status = 'Available' THEN 1 ELSE 0 END) AS available,
            SUM(CASE WHEN b.status = 'Cleaning' THEN 1 ELSE 0 END) AS cleaning,
            SUM(CASE WHEN b.status = 'Maintenance' THEN 1 ELSE 0 END) AS maintenance,
            ROUND(100.0 * SUM(CASE WHEN b.status = 'Occupied' THEN 1 ELSE 0 END) / c.total_beds, 1) AS occupancy_rate
        FROM icu_capacity c
        JOIN bed_status b ON b.unit = c.unit
        WHERE c.unit IN ({placeholders})
        GROUP BY c.unit, c.total_beds
        ORDER BY occupancy_rate DESC
        """,
        selected_units,
    )


def fetch_patient_status(selected_units: list[str]) -> pd.DataFrame:
    placeholders = ",".join("?" for _ in selected_units)
    return execute_df(
        f"""
        WITH latest_vitals AS (
            SELECT *
            FROM (
                SELECT
                    v.*,
                    ROW_NUMBER() OVER (PARTITION BY patient_id ORDER BY recorded_at DESC) AS rn
                FROM vitals v
            )
            WHERE rn = 1
        ),
        open_alerts AS (
            SELECT patient_id, COUNT(*) AS open_alerts
            FROM alerts
            WHERE status IN ('Open', 'Acknowledged') AND patient_id IS NOT NULL
            GROUP BY patient_id
        )
        SELECT
            p.patient_id,
            p.patient_name,
            p.unit,
            p.bed,
            p.age,
            p.sex,
            p.attending,
            p.diagnosis,
            p.status,
            p.acuity,
            p.ventilated,
            p.isolation,
            p.discharge_probability,
            COALESCE(o.open_alerts, 0) AS open_alerts,
            lv.heart_rate,
            lv.spo2,
            lv.mean_arterial_pressure,
            lv.respiratory_rate,
            lv.temperature,
            lv.acuity_score
        FROM patients p
        LEFT JOIN latest_vitals lv ON lv.patient_id = p.patient_id
        LEFT JOIN open_alerts o ON o.patient_id = p.patient_id
        WHERE p.unit IN ({placeholders})
        ORDER BY p.acuity DESC, open_alerts DESC, p.unit, p.bed
        """,
        selected_units,
    )


def fetch_alerts(selected_units: list[str], selected_severities: list[str]) -> pd.DataFrame:
    unit_placeholders = ",".join("?" for _ in selected_units)
    severity_placeholders = ",".join("?" for _ in selected_severities)
    return execute_df(
        f"""
        SELECT
            a.id,
            a.unit,
            a.category,
            a.severity,
            a.message,
            a.created_at,
            a.status,
            COALESCE(p.patient_name, 'Unit-level') AS patient_name,
            CASE a.severity
                WHEN 'Critical' THEN 1
                WHEN 'High' THEN 2
                WHEN 'Medium' THEN 3
                ELSE 4
            END AS severity_rank
        FROM alerts a
        LEFT JOIN patients p ON p.patient_id = a.patient_id
        WHERE a.unit IN ({unit_placeholders})
          AND a.severity IN ({severity_placeholders})
          AND a.status IN ('Open', 'Acknowledged')
        ORDER BY severity_rank, a.created_at DESC
        """,
        [*selected_units, *selected_severities],
    )


def fetch_equipment(selected_units: list[str]) -> pd.DataFrame:
    placeholders = ",".join("?" for _ in selected_units)
    return execute_df(
        f"""
        SELECT
            unit,
            category,
            COUNT(*) AS total_assets,
            SUM(CASE WHEN status = 'Available' THEN 1 ELSE 0 END) AS available,
            SUM(CASE WHEN status = 'In Use' THEN 1 ELSE 0 END) AS in_use,
            SUM(CASE WHEN status = 'Cleaning' THEN 1 ELSE 0 END) AS cleaning,
            SUM(CASE WHEN status = 'Maintenance' THEN 1 ELSE 0 END) AS maintenance,
            ROUND(100.0 * SUM(CASE WHEN status = 'Available' THEN 1 ELSE 0 END) / COUNT(*), 1) AS availability_rate
        FROM equipment
        WHERE unit IN ({placeholders})
        GROUP BY unit, category
        ORDER BY unit, category
        """,
        selected_units,
    )


def fetch_ops(selected_units: list[str]) -> pd.DataFrame:
    placeholders = ",".join("?" for _ in selected_units)
    df = execute_df(
        f"""
        SELECT
            recorded_at,
            unit,
            occupied_beds,
            staff_on_shift,
            staff_required,
            admissions,
            discharges,
            transfer_requests,
            avg_wait_minutes,
            lab_turnaround_minutes
        FROM ops_metrics
        WHERE unit IN ({placeholders})
        ORDER BY recorded_at
        """,
        selected_units,
    )
    df["recorded_at"] = pd.to_datetime(df["recorded_at"])
    return df


def build_summary(
    occupancy: pd.DataFrame,
    patients: pd.DataFrame,
    alerts: pd.DataFrame,
    equipment: pd.DataFrame,
    ops: pd.DataFrame,
) -> dict[str, float | int | str]:
    total_beds = int(occupancy["total_beds"].sum())
    occupied = int(occupancy["occupied"].sum())
    available = int(occupancy["available"].sum())
    open_alerts = int((alerts["status"] == "Open").sum()) if not alerts.empty else 0
    critical_alerts = int((alerts["severity"] == "Critical").sum()) if not alerts.empty else 0
    available_equipment = int(equipment["available"].sum()) if not equipment.empty else 0
    total_equipment = int(equipment["total_assets"].sum()) if not equipment.empty else 0
    latest_ops = latest_ops_by_unit(ops)
    staff_required = int(latest_ops["staff_required"].sum()) if not latest_ops.empty else 0
    staff_on_shift = int(latest_ops["staff_on_shift"].sum()) if not latest_ops.empty else 0
    avg_wait = float(latest_ops["avg_wait_minutes"].mean()) if not latest_ops.empty else 0
    vented = int(patients["ventilated"].sum()) if not patients.empty else 0

    return {
        "total_beds": total_beds,
        "occupied": occupied,
        "available": available,
        "occupancy_rate": occupied / total_beds if total_beds else 0,
        "open_alerts": open_alerts,
        "critical_alerts": critical_alerts,
        "equipment_rate": available_equipment / total_equipment if total_equipment else 0,
        "staff_coverage": staff_on_shift / staff_required if staff_required else 0,
        "avg_wait": avg_wait,
        "vented": vented,
    }


def latest_ops_by_unit(ops: pd.DataFrame) -> pd.DataFrame:
    if ops.empty:
        return ops
    return ops.sort_values("recorded_at").groupby("unit", as_index=False).tail(1)


def forecast_occupancy(ops: pd.DataFrame, total_beds: int) -> pd.DataFrame:
    if ops.empty:
        return pd.DataFrame(columns=["recorded_at", "occupied_beds", "series"])

    total = (
        ops.groupby("recorded_at", as_index=False)["occupied_beds"]
        .sum()
        .sort_values("recorded_at")
        .tail(48)
    )
    observed = total.rename(columns={"occupied_beds": "beds"})
    observed["series"] = "Observed"

    x = (observed["recorded_at"] - observed["recorded_at"].min()).dt.total_seconds() / 3600
    y = observed["beds"].astype(float)
    if len(observed) >= 3 and y.nunique() > 1:
        slope, intercept = np.polyfit(x, y, 1)
    else:
        slope, intercept = 0, float(y.iloc[-1])

    last_time = observed["recorded_at"].max()
    last_x = float(x.iloc[-1])
    forecast_rows = []
    for step in range(1, 13):
        forecast_time = last_time + timedelta(hours=step)
        value = float(np.clip(intercept + slope * (last_x + step), 0, total_beds))
        forecast_rows.append({"recorded_at": forecast_time, "beds": value, "series": "Forecast"})

    return pd.concat([observed, pd.DataFrame(forecast_rows)], ignore_index=True)


def render_metric_grid(summary: dict[str, float | int | str]) -> None:
    row_one = st.columns(3)
    row_two = st.columns(3)
    row_one[0].metric("ICU Occupancy", f"{summary['occupancy_rate']:.0%}", f"{summary['occupied']} / {summary['total_beds']} beds")
    row_one[1].metric("Open Alerts", f"{summary['open_alerts']}", f"{summary['critical_alerts']} critical")
    row_one[2].metric("Available Beds", f"{summary['available']}", "ready now")
    row_two[0].metric("Equipment Ready", f"{summary['equipment_rate']:.0%}", "available assets")
    row_two[1].metric("Staff Coverage", f"{summary['staff_coverage']:.0%}", "on shift / required")
    row_two[2].metric("ED Wait", f"{summary['avg_wait']:.0f} min", "latest average")


def make_occupancy_chart(occupancy: pd.DataFrame) -> go.Figure:
    chart_df = occupancy.melt(
        id_vars=["unit"],
        value_vars=["occupied", "available", "cleaning", "maintenance"],
        var_name="status",
        value_name="beds",
    )
    status_order = ["occupied", "available", "cleaning", "maintenance"]
    color_map = {
        "occupied": "#7c3aed",
        "available": "#059669",
        "cleaning": "#d97706",
        "maintenance": "#dc2626",
    }
    fig = px.bar(
        chart_df,
        x="unit",
        y="beds",
        color="status",
        barmode="stack",
        category_orders={"status": status_order},
        color_discrete_map=color_map,
        text_auto=True,
    )
    fig.update_layout(
        title="ICU Bed State by Unit",
        yaxis_title="Beds",
        xaxis_title=None,
        legend_title=None,
        margin=dict(l=10, r=10, t=48, b=10),
        height=360,
    )
    return fig


def make_forecast_chart(forecast: pd.DataFrame, total_beds: int) -> go.Figure:
    fig = px.line(
        forecast,
        x="recorded_at",
        y="beds",
        color="series",
        color_discrete_map={"Observed": "#2563eb", "Forecast": "#c2410c"},
        markers=True,
    )
    fig.add_hrect(
        y0=total_beds * 0.9,
        y1=total_beds,
        fillcolor="#fee2e2",
        opacity=0.35,
        line_width=0,
    )
    fig.update_layout(
        title="Predictive Occupancy Trend",
        yaxis_title="Occupied beds",
        xaxis_title=None,
        legend_title=None,
        margin=dict(l=10, r=10, t=48, b=10),
        height=360,
    )
    fig.update_yaxes(range=[0, max(total_beds, forecast["beds"].max() + 3)])
    return fig


def make_patient_status_chart(patients: pd.DataFrame) -> go.Figure:
    counts = patients.groupby(["unit", "status"], as_index=False).size()
    fig = px.bar(
        counts,
        x="unit",
        y="size",
        color="status",
        barmode="group",
        color_discrete_map={key: STATUS_COLORS.get(key, "#64748b") for key in counts["status"].unique()},
        text_auto=True,
    )
    fig.update_layout(
        title="Patient Status Indicators",
        yaxis_title="Patients",
        xaxis_title=None,
        legend_title=None,
        margin=dict(l=10, r=10, t=48, b=10),
        height=330,
    )
    return fig


def make_alert_chart(alerts: pd.DataFrame) -> go.Figure:
    if alerts.empty:
        fig = go.Figure()
        fig.update_layout(title="Alert Monitoring", height=330)
        return fig

    counts = (
        alerts.groupby(["category", "severity"], as_index=False)
        .size()
        .sort_values(["category", "severity"])
    )
    fig = px.bar(
        counts,
        x="category",
        y="size",
        color="severity",
        barmode="stack",
        category_orders={"severity": SEVERITY_ORDER},
        color_discrete_map={severity: STATUS_COLORS[severity] for severity in SEVERITY_ORDER},
        text_auto=True,
    )
    fig.update_layout(
        title="Alert Monitoring",
        yaxis_title="Active alerts",
        xaxis_title=None,
        legend_title=None,
        margin=dict(l=10, r=10, t=48, b=10),
        height=330,
    )
    return fig


def make_equipment_chart(equipment: pd.DataFrame) -> go.Figure:
    totals = equipment.groupby("category", as_index=False)[["available", "in_use", "cleaning", "maintenance"]].sum()
    chart_df = totals.melt(id_vars=["category"], var_name="status", value_name="assets")
    fig = px.bar(
        chart_df,
        x="category",
        y="assets",
        color="status",
        barmode="stack",
        color_discrete_map={
            "available": "#059669",
            "in_use": "#2563eb",
            "cleaning": "#d97706",
            "maintenance": "#dc2626",
        },
        text_auto=True,
    )
    fig.update_layout(
        title="Equipment Availability",
        yaxis_title="Assets",
        xaxis_title=None,
        legend_title=None,
        margin=dict(l=10, r=10, t=48, b=10),
        height=350,
    )
    return fig


def make_kpi_chart(ops: pd.DataFrame) -> go.Figure:
    latest = latest_ops_by_unit(ops)
    if latest.empty:
        return go.Figure()
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=latest["unit"],
            y=latest["staff_on_shift"],
            name="Staff on shift",
            marker_color="#2563eb",
            text=latest["staff_on_shift"],
            textposition="auto",
        )
    )
    fig.add_trace(
        go.Bar(
            x=latest["unit"],
            y=latest["staff_required"],
            name="Staff required",
            marker_color="#dc2626",
            text=latest["staff_required"],
            textposition="auto",
        )
    )
    fig.update_layout(
        title="Operational Staffing KPI",
        yaxis_title="Staff count",
        xaxis_title=None,
        barmode="group",
        legend_title=None,
        margin=dict(l=10, r=10, t=48, b=10),
        height=350,
    )
    return fig


def make_flow_chart(ops: pd.DataFrame) -> go.Figure:
    if ops.empty:
        return go.Figure()
    hourly = (
        ops.groupby("recorded_at", as_index=False)[
            ["admissions", "discharges", "transfer_requests", "avg_wait_minutes", "lab_turnaround_minutes"]
        ]
        .sum()
        .tail(36)
    )
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=hourly["recorded_at"], y=hourly["admissions"], name="Admissions", line=dict(color="#2563eb")))
    fig.add_trace(go.Scatter(x=hourly["recorded_at"], y=hourly["discharges"], name="Discharges", line=dict(color="#059669")))
    fig.add_trace(go.Scatter(x=hourly["recorded_at"], y=hourly["transfer_requests"], name="Transfers", line=dict(color="#7c3aed")))
    fig.add_trace(
        go.Scatter(
            x=hourly["recorded_at"],
            y=hourly["avg_wait_minutes"],
            name="Avg wait min",
            yaxis="y2",
            line=dict(color="#c2410c", dash="dot"),
        )
    )
    fig.update_layout(
        title="Patient Flow and Wait Pressure",
        yaxis=dict(title="Volume"),
        yaxis2=dict(title="Minutes", overlaying="y", side="right", showgrid=False),
        xaxis_title=None,
        legend_title=None,
        margin=dict(l=10, r=10, t=48, b=10),
        height=360,
    )
    return fig


def format_patient_table(patients: pd.DataFrame) -> pd.DataFrame:
    table = patients[
        [
            "patient_name",
            "unit",
            "bed",
            "status",
            "acuity",
            "open_alerts",
            "heart_rate",
            "spo2",
            "mean_arterial_pressure",
            "respiratory_rate",
            "temperature",
            "ventilated",
            "isolation",
            "discharge_probability",
            "attending",
            "diagnosis",
        ]
    ].copy()
    table["ventilated"] = table["ventilated"].map({1: "Yes", 0: "No"})
    table["isolation"] = table["isolation"].map({1: "Yes", 0: "No"})
    table["discharge_probability"] = (table["discharge_probability"] * 100).round(0).astype(int).astype(str) + "%"
    table.columns = [
        "Patient",
        "Unit",
        "Bed",
        "Status",
        "Acuity",
        "Alerts",
        "HR",
        "SpO2",
        "MAP",
        "RR",
        "Temp",
        "Vent",
        "Iso",
        "Discharge",
        "Attending",
        "Diagnosis",
    ]
    return table


def format_alert_table(alerts: pd.DataFrame) -> pd.DataFrame:
    if alerts.empty:
        return pd.DataFrame(columns=["Severity", "Status", "Unit", "Patient", "Category", "Message", "Created"])
    table = alerts[["severity", "status", "unit", "patient_name", "category", "message", "created_at"]].copy()
    table.columns = ["Severity", "Status", "Unit", "Patient", "Category", "Message", "Created"]
    return table


def inject_styles() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: #f6f8fb;
            color: #111827;
        }
        .block-container {
            max-width: 1600px;
            padding-top: 1.1rem;
            padding-bottom: 1.6rem;
        }
        [data-testid="stMetric"] {
            background: #ffffff;
            border: 1px solid #d8dee8;
            border-radius: 8px;
            padding: 0.85rem 0.9rem;
            box-shadow: 0 1px 2px rgba(17, 24, 39, 0.04);
        }
        [data-testid="stMetricLabel"] {
            color: #475569;
        }
        div[data-testid="stDataFrame"] {
            border: 1px solid #d8dee8;
            border-radius: 8px;
            overflow: hidden;
            background: #ffffff;
        }
        section[data-testid="stSidebar"] {
            background: #ffffff;
            border-right: 1px solid #d8dee8;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        .subtle {
            color: #64748b;
            font-size: 0.95rem;
        }
        .section-label {
            color: #334155;
            font-weight: 700;
            margin-top: 0.4rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="ICU Monitoring Dashboard",
        page_icon="hospital",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    initialize_database()
    inject_styles()

    st.sidebar.title("Operations Controls")
    selected_units = st.sidebar.multiselect(
        "ICU units",
        options=list(UNITS.keys()),
        default=list(UNITS.keys()),
    )
    if not selected_units:
        selected_units = list(UNITS.keys())

    selected_severities = st.sidebar.multiselect(
        "Alert severity",
        options=SEVERITY_ORDER,
        default=SEVERITY_ORDER,
    )
    if not selected_severities:
        selected_severities = SEVERITY_ORDER

    refresh_seconds = st.sidebar.slider("Refresh interval", 10, 120, 30, step=5)
    live_refresh = st.sidebar.toggle("Live refresh", value=False)
    if st.sidebar.button("Refresh now", use_container_width=True):
        st.rerun()

    occupancy = fetch_occupancy(selected_units)
    patients = fetch_patient_status(selected_units)
    alerts = fetch_alerts(selected_units, selected_severities)
    equipment = fetch_equipment(selected_units)
    ops = fetch_ops(selected_units)
    summary = build_summary(occupancy, patients, alerts, equipment, ops)
    forecast = forecast_occupancy(ops, int(summary["total_beds"]))

    st.title("ICU Monitoring & Hospital Operations Dashboard")
    st.markdown(
        f"<div class='subtle'>SQL-backed operations view refreshed {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.</div>",
        unsafe_allow_html=True,
    )

    render_metric_grid(summary)

    overview_tab, patients_tab, alerts_tab, equipment_tab, trends_tab = st.tabs(
        ["Overview", "Patients", "Alerts", "Equipment", "Predictive Trends"]
    )

    with overview_tab:
        left, right = st.columns([1.08, 1])
        with left:
            st.plotly_chart(make_occupancy_chart(occupancy), use_container_width=True, key="overview_occupancy")
        with right:
            st.plotly_chart(
                make_forecast_chart(forecast, int(summary["total_beds"])),
                use_container_width=True,
                key="overview_forecast",
            )

        left, right = st.columns([1, 1])
        with left:
            st.plotly_chart(make_patient_status_chart(patients), use_container_width=True, key="overview_patients")
        with right:
            st.plotly_chart(make_alert_chart(alerts), use_container_width=True, key="overview_alerts")

    with patients_tab:
        status_cols = st.columns(4)
        status_counts = patients["status"].value_counts().to_dict()
        for col, status in zip(status_cols, ["Critical", "Guarded", "Stable", "Improving"]):
            col.metric(status, status_counts.get(status, 0))
        st.dataframe(
            format_patient_table(patients),
            use_container_width=True,
            height=560,
            hide_index=True,
        )

    with alerts_tab:
        c1, c2 = st.columns([0.95, 1.05])
        with c1:
            st.plotly_chart(make_alert_chart(alerts), use_container_width=True, key="alerts_chart")
        with c2:
            st.dataframe(format_alert_table(alerts), use_container_width=True, height=330, hide_index=True)

    with equipment_tab:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(make_equipment_chart(equipment), use_container_width=True, key="equipment_chart")
        with c2:
            equipment_table = equipment.copy()
            equipment_table.columns = [
                "Unit",
                "Category",
                "Total",
                "Available",
                "In Use",
                "Cleaning",
                "Maintenance",
                "Availability %",
            ]
            st.dataframe(equipment_table, use_container_width=True, height=350, hide_index=True)

    with trends_tab:
        c1, c2 = st.columns([1, 1])
        with c1:
            st.plotly_chart(make_kpi_chart(ops), use_container_width=True, key="staffing_chart")
        with c2:
            st.plotly_chart(make_flow_chart(ops), use_container_width=True, key="flow_chart")

        latest = latest_ops_by_unit(ops)
        latest_display = latest[
            [
                "unit",
                "occupied_beds",
                "staff_on_shift",
                "staff_required",
                "admissions",
                "discharges",
                "transfer_requests",
                "avg_wait_minutes",
                "lab_turnaround_minutes",
            ]
        ].copy()
        latest_display.columns = [
            "Unit",
            "Occupied",
            "Staff On",
            "Staff Need",
            "Admissions",
            "Discharges",
            "Transfers",
            "ED Wait",
            "Lab TAT",
        ]
        st.dataframe(latest_display, use_container_width=True, hide_index=True)

    if live_refresh:
        time.sleep(refresh_seconds)
        st.rerun()


if __name__ == "__main__":
    main()
