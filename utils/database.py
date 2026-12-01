from __future__ import annotations

import os
import sqlite3
from typing import Dict, Optional

import pandas as pd


SCHEMA = """
CREATE TABLE IF NOT EXISTS dim_month (
    month_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    month_name TEXT UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS dim_day (
    day_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    day_name TEXT UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS dim_team (
    team_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    team_name TEXT UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS dim_hunter (
    hunter_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    hunter_name TEXT UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS dim_weapon (
    weapon_id   INTEGER PRIMARY KEY AUTOINCREMENT,
    weapon_name TEXT UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS dim_time (
    time_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    time_of_day TEXT UNIQUE NOT NULL
);
CREATE TABLE IF NOT EXISTS fact_hunt (
    match_id            INTEGER PRIMARY KEY AUTOINCREMENT,
    month_id            INTEGER REFERENCES dim_month(month_id),
    day_id              INTEGER REFERENCES dim_day(day_id),
    team_id             INTEGER REFERENCES dim_team(team_id),
    hunter_id           INTEGER REFERENCES dim_hunter(hunter_id),
    primary_weapon_id   INTEGER REFERENCES dim_weapon(weapon_id),
    secondary_weapon_id INTEGER REFERENCES dim_weapon(weapon_id),
    time_id             INTEGER REFERENCES dim_time(time_id),
    event               TEXT,
    bounties_on_map     REAL,
    tokens_extracted    REAL,
    survived            TEXT,
    no_of_kills         REAL,
    no_of_assists       REAL,
    engaged_with_enemies TEXT,
    survived_flag       INTEGER,
    event_flag          INTEGER,
    engaged_flag        INTEGER,
    kills_minmax        REAL,
    kills_zscore        REAL,
    kills_robust        REAL
);
"""


QUERIES: Dict[str, str] = {
    "kills_by_team_hunter": """
        SELECT t.team_name,
               h.hunter_name,
               COUNT(*)                AS matches,
               ROUND(AVG(f.no_of_kills), 3) AS avg_kills,
               SUM(f.no_of_kills)      AS total_kills,
               MAX(f.no_of_kills)      AS max_kills
        FROM fact_hunt f
        JOIN dim_team   t ON f.team_id    = t.team_id
        JOIN dim_hunter h ON f.hunter_id  = h.hunter_id
        GROUP BY t.team_name, h.hunter_name
        ORDER BY total_kills DESC;
    """,
    "weapon_time_usage": """
        SELECT w.weapon_name        AS primary_weapon,
               td.time_of_day,
               COUNT(*)            AS matches,
               ROUND(AVG(f.no_of_kills), 3) AS avg_kills,
               SUM(f.no_of_assists) AS total_assists,
               SUM(f.tokens_extracted) AS total_tokens
        FROM fact_hunt f
        JOIN dim_weapon w  ON f.primary_weapon_id = w.weapon_id
        JOIN dim_time   td ON f.time_id           = td.time_id
        GROUP BY w.weapon_name, td.time_of_day
        ORDER BY matches DESC;
    """,
    "month_day_team_aggregates": """
        SELECT m.month_name,
               d.day_name,
               t.team_name,
               COUNT(*)                AS matches,
               ROUND(AVG(f.no_of_kills), 3) AS avg_kills,
               SUM(f.tokens_extracted) AS total_tokens,
               SUM(CASE WHEN f.survived = 'Yes' THEN 1 ELSE 0 END) AS survivals
        FROM fact_hunt f
        JOIN dim_month m ON f.month_id = m.month_id
        JOIN dim_day   d ON f.day_id   = d.day_id
        JOIN dim_team  t ON f.team_id  = t.team_id
        GROUP BY m.month_name, d.day_name, t.team_name
        ORDER BY matches DESC;
    """,
    "high_kill_groups": """
        SELECT t.team_name,
               h.hunter_name,
               COUNT(*) AS matches,
               ROUND(AVG(f.no_of_kills), 3) AS avg_kills
        FROM fact_hunt f
        JOIN dim_team   t ON f.team_id   = t.team_id
        JOIN dim_hunter h ON f.hunter_id = h.hunter_id
        GROUP BY t.team_name, h.hunter_name
        HAVING AVG(f.no_of_kills) > 1.0
        ORDER BY avg_kills DESC;
    """,
    "survival_by_hunter": """
        SELECT h.hunter_name,
               COUNT(*) AS matches,
               SUM(f.survived_flag) AS survivals,
               ROUND(100.0 * SUM(f.survived_flag) / COUNT(*), 2) AS survival_rate,
               ROUND(AVG(f.no_of_kills), 3) AS avg_kills
        FROM fact_hunt f
        JOIN dim_hunter h ON f.hunter_id = h.hunter_id
        GROUP BY h.hunter_name
        ORDER BY survival_rate DESC;
    """,
}


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(conn: sqlite3.Connection) -> None:
    conn.executescript(SCHEMA)
    conn.commit()

def _dim_id(conn: sqlite3.Connection, table: str, name_col: str, value) -> int:
    value = "Unknown" if (value is None or (isinstance(value, float) and pd.isna(value))) else str(value)
    cur = conn.execute(f"INSERT OR IGNORE INTO {table} ({name_col}) VALUES (?);", (value,))
    conn.commit()
    # primary key naming: dim_month -> month_id etc. Derive from table name.
    pk = table.replace("dim_", "") + "_id"  # month_id, day_id, ...
    # handle plural-ish: team, hunter, weapon, time already singular; month/day fine
    row = conn.execute(f"SELECT {pk} FROM {table} WHERE {name_col} = ?;", (value,)).fetchone()
    if row is None:
        # weapon uses weapon_id (already), time -> time_id, ok
        row = conn.execute(f"SELECT * FROM {table} WHERE {name_col} = ?;", (value,)).fetchone()
        return int(row[0])
    return int(row[0])


def populate(conn: sqlite3.Connection, df: pd.DataFrame) -> int:
    """Insert cleaned/normalized dataframe into the star schema. Returns row count."""
    init_db(conn)
    inserted = 0
    for _, r in df.iterrows():
        month_id = _dim_id(conn, "dim_month", "month_name", r.get("Month"))
        day_id = _dim_id(conn, "dim_day", "day_name", r.get("Day"))
        team_id = _dim_id(conn, "dim_team", "team_name", r.get("Teams"))
        hunter_id = _dim_id(conn, "dim_hunter", "hunter_name", r.get("Hunter"))
        pw_id = _dim_id(conn, "dim_weapon", "weapon_name", r.get("Primary"))
        sw_id = _dim_id(conn, "dim_weapon", "weapon_name", r.get("Secondary"))
        time_id = _dim_id(conn, "dim_time", "time_of_day", r.get("Time_of_Day"))

        conn.execute(
            """INSERT INTO fact_hunt (
                month_id, day_id, team_id, hunter_id, primary_weapon_id, secondary_weapon_id,
                time_id, event, bounties_on_map, tokens_extracted, survived, no_of_kills,
                no_of_assists, engaged_with_enemies, survived_flag, event_flag, engaged_flag,
                kills_minmax, kills_zscore, kills_robust
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?);""",
            (
                month_id, day_id, team_id, hunter_id, pw_id, sw_id, time_id,
                r.get("Event"), float(r.get("Bounties_on_Map", 0) or 0),
                float(r.get("Tokens_Extracted", 0) or 0), r.get("Survived"),
                float(r.get("No_of_Kills", 0) or 0), float(r.get("No_of_Assists", 0) or 0),
                r.get("Engaged_with_Enemies"),
                int(r.get("Survived_flag", 0)), int(r.get("Event_flag", 0)), int(r.get("Engaged_flag", 0)),
                float(r.get("No_of_Kills_minmax", 0) or 0) if "No_of_Kills_minmax" in r else None,
                float(r.get("No_of_Kills_zscore", 0) or 0) if "No_of_Kills_zscore" in r else None,
                float(r.get("No_of_Kills_robust", 0) or 0) if "No_of_Kills_robust" in r else None,
            ),
        )
        inserted += 1
    conn.commit()
    return inserted


def run_query(conn: sqlite3.Connection, sql: str) -> pd.DataFrame:
    return pd.read_sql_query(sql, conn)


def run_all(conn: sqlite3.Connection) -> Dict[str, pd.DataFrame]:
    return {name: run_query(conn, sql) for name, sql in QUERIES.items()}


def build_database(db_path: str, df: pd.DataFrame) -> str:
    """Create (or recreate) the SQLite DB from a dataframe. Returns db_path."""
    if os.path.exists(db_path):
        os.remove(db_path)
    conn = connect(db_path)
    try:
        init_db(conn)
        populate(conn, df)
    finally:
        conn.close()
    return db_path


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from utils.preprocessing import build_dataset

    here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path = os.path.join(here, "data", "Hunt_Data-Project1.csv")
    ds = build_dataset(csv_path)
    db_path = os.path.join(here, "data", "hunt.db")
    build_database(db_path, ds)
    conn = connect(db_path)
    for name, q in QUERIES.items():
        print("\n===", name, "===")
        print(run_query(conn, q).head())
    conn.close()