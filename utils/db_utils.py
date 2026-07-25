"""
DB Utilities — Postgres (Azure)
================================
Handles persistence of generated scenario prompts to the
documentai.scenario_prompts table on the agenticspikes Postgres instance.

Table schema (already created):
    id            SERIAL PRIMARY KEY
    scenario_id   VARCHAR(100) NOT NULL UNIQUE
    scenario_name VARCHAR(255)
    description   TEXT
    version       VARCHAR(20)  DEFAULT '1.0'
    prompts       JSONB        NOT NULL
    created_at    TIMESTAMPTZ  DEFAULT NOW()
    updated_at    TIMESTAMPTZ  DEFAULT NOW()

Usage:
    from utils.db_utils import save_scenario_prompts, fetch_scenario_prompts

    row_id = save_scenario_prompts(
        scenario_id="quantuvis",
        scenario_name="Quantuvis Download Package",
        description="...",
        version="1.0",
        prompts={"stages": {...}},
    )

    all_prompts  = fetch_scenario_prompts("quantuvis")
    login_stage  = fetch_scenario_prompts("quantuvis", stage="login")
"""

import os
import json
from typing import Any, Dict, Optional

from dotenv import load_dotenv

load_dotenv()


def _require_env(name: str) -> str:
    """Return an environment variable or raise with a clear setup message."""
    value = os.getenv(name)
    if not value:
        raise EnvironmentError(
            f"Missing required environment variable '{name}'. "
            f"Copy .env.example to .env and fill in your database credentials."
        )
    return value


def _db_settings() -> Dict[str, str]:
    """Load Postgres connection settings from environment variables."""
    return {
        "host": _require_env("AGENTICSPIKES_POSTGRES_DB_HOST"),
        "port": os.getenv("AGENTICSPIKES_POSTGRES_DB_PORT", "5432"),
        "dbname": _require_env("AGENTICSPIKES_POSTGRES_DB_NAME"),
        "user": _require_env("AGENTICSPIKES_POSTGRES_DB_USER"),
        "password": _require_env("AGENTICSPIKES_POSTGRES_DB_PASSWORD"),
    }

_TABLE = "documentai.scenario_prompts"


# ---------------------------------------------------------------------------
# Connection
# ---------------------------------------------------------------------------

def get_db_connection():
    """
    Returns a live psycopg2 connection to the agenticspikes Postgres instance.
    Azure Postgres requires SSL; sslmode='require' is enforced here.
    """
    try:
        import psycopg2
    except ImportError as exc:
        raise ImportError(
            "psycopg2 is required for DB operations. "
            "Install it with: pip install psycopg2-binary"
        ) from exc

    settings = _db_settings()
    return psycopg2.connect(
        host=settings["host"],
        port=int(settings["port"]),
        dbname=settings["dbname"],
        user=settings["user"],
        password=settings["password"],
        sslmode="require",
        connect_timeout=10,
    )


def test_connection() -> bool:
    """
    Verifies the DB connection is reachable.
    Returns True on success, prints the error and returns False on failure.
    """
    try:
        conn = get_db_connection()
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        conn.close()
        print(f"  [db] Connection OK")
        return True
    except Exception as exc:
        print(f"  [db] Connection FAILED: {exc}")
        return False


# ---------------------------------------------------------------------------
# Write
# ---------------------------------------------------------------------------

def save_scenario_prompts(
    scenario_id: str,
    scenario_name: str,
    description: str,
    version: str,
    prompts: Dict[str, Any],
) -> int:
    """
    Upserts a scenario's prompts into documentai.scenario_prompts.

    On conflict (same scenario_id) it overwrites scenario_name, description,
    version, prompts, and updates updated_at — created_at is never touched.

    Parameters
    ----------
    scenario_id   : Unique scenario key, e.g. "quantuvis"
    scenario_name : Human-readable name
    description   : One-sentence description
    version       : Prompt version string, e.g. "1.0"
    prompts       : Full prompts dict { "stages": { "login": {...}, ... } }

    Returns
    -------
    int : The database row id of the upserted record.
    """
    import psycopg2.extras

    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"""
                INSERT INTO {_TABLE}
                    (scenario_id, scenario_name, description, version, prompts,
                     created_at, updated_at)
                VALUES (%s, %s, %s, %s, %s, NOW(), NOW())
                ON CONFLICT (scenario_id) DO UPDATE SET
                    scenario_name = EXCLUDED.scenario_name,
                    description   = EXCLUDED.description,
                    version       = EXCLUDED.version,
                    prompts       = EXCLUDED.prompts,
                    updated_at    = NOW()
                RETURNING id
                """,
                (
                    scenario_id,
                    scenario_name,
                    description,
                    version,
                    psycopg2.extras.Json(prompts),
                ),
            )
            row_id = cur.fetchone()[0]
        conn.commit()
        return row_id
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# Read
# ---------------------------------------------------------------------------

def fetch_scenario_prompts(
    scenario_id: str,
    stage: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """
    Fetches prompts for a scenario from the DB.

    Parameters
    ----------
    scenario_id : Scenario key, e.g. "quantuvis"
    stage       : Optional stage name ("login", "navigate", "filter", …).
                  When provided, returns only that stage's sub-dict.
                  When None, returns the full prompts JSONB column.

    Returns
    -------
    dict or None if no row found.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            if stage:
                cur.execute(
                    f"SELECT prompts->'stages'->%s FROM {_TABLE} WHERE scenario_id = %s",
                    (stage, scenario_id),
                )
            else:
                cur.execute(
                    f"SELECT prompts FROM {_TABLE} WHERE scenario_id = %s",
                    (scenario_id,),
                )
            row = cur.fetchone()
            return row[0] if row else None
    finally:
        conn.close()


def list_saved_scenarios() -> list:
    """
    Returns a list of (scenario_id, scenario_name, version, updated_at)
    for every row currently in the table.
    """
    conn = get_db_connection()
    try:
        with conn.cursor() as cur:
            cur.execute(
                f"SELECT scenario_id, scenario_name, version, updated_at "
                f"FROM {_TABLE} ORDER BY updated_at DESC"
            )
            return cur.fetchall()
    finally:
        conn.close()


# ---------------------------------------------------------------------------
# CLI helper
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("Testing DB connection...")
    if test_connection():
        rows = list_saved_scenarios()
        if rows:
            print(f"\nSaved scenarios ({len(rows)}):")
            for r in rows:
                print(f"  {r[0]:<20} {r[1]:<35} v{r[2]}  updated={r[3]}")
        else:
            print("  No scenarios saved yet.")
