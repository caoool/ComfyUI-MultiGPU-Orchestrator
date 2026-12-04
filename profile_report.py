"""Report historical learned-profile counts without opening the writer store."""

from __future__ import annotations

import asyncio
import sqlite3
from contextlib import closing
from pathlib import Path

if __package__:
    from .auto_profiles import DEFAULT_MARGIN_MIB, DEFAULT_MARGIN_PERCENT, DEFAULT_MIN_SAMPLES, PROFILE_DATABASE
else:
    from auto_profiles import DEFAULT_MARGIN_MIB, DEFAULT_MARGIN_PERCENT, DEFAULT_MIN_SAMPLES, PROFILE_DATABASE


def _read_counts(directory: str) -> tuple[str, int | None, int | None]:
    database = Path(directory) / PROFILE_DATABASE
    # Largest observation whose padded budget fits in a SQLite integer.
    largest_peak = ((2**63 - 1 - DEFAULT_MARGIN_MIB) * 100) // (100 + DEFAULT_MARGIN_PERCENT)
    try:
        database.stat()
        uri = database.absolute().as_uri() + "?mode=ro"
        with closing(sqlite3.connect(uri, uri=True, timeout=0.2)) as db:
            columns = {row[1] for row in db.execute("PRAGMA table_info(profiles)")}
            # Workers add the OOM floor when opening older stores for writing.
            floor = "floor_mib" if "floor_mib" in columns else "0"
            total, eligible = db.execute(f"""SELECT COUNT(*), COUNT(CASE WHEN
                typeof(generation) = 'integer' AND generation >= 0
                AND typeof(samples) = 'integer' AND samples >= ?
                AND typeof(high_mib) = 'integer' AND high_mib BETWEEN 1 AND ?
                AND typeof({floor}) = 'integer' AND {floor} BETWEEN 0 AND ?
                THEN 1 END) FROM profiles""", (DEFAULT_MIN_SAMPLES, largest_peak, largest_peak)).fetchone()
        return ("ready" if total else "empty"), eligible, total - eligible
    except FileNotFoundError:
        return "empty", 0, 0
    except (OSError, sqlite3.Error, ValueError):
        return "unavailable", None, None


async def profile_summary(directory: str | None) -> dict:
    status, eligible, calibrating = "disabled", None, None
    if directory:
        status, eligible, calibrating = await asyncio.to_thread(_read_counts, directory)
    return {
        "configured": bool(directory),
        "scope": "historical_all_devices_and_runtimes",
        "store_status": status,
        "eligible_profiles": eligible,
        "calibrating_profiles": calibrating,
    }
