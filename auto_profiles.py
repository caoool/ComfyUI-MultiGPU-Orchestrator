"""Persist isolated VRAM measurements for a physical GPU and runtime configuration."""

from __future__ import annotations

import hashlib
import logging
import re
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MARGIN_PERCENT = 25
DEFAULT_MARGIN_MIB = 512
DEFAULT_MIN_SAMPLES = 1
PROFILE_DATABASE = "auto-profiles-v1.sqlite3"
_SQLITE_MAX = 2**63 - 1
_GRAPH_KEY = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ProfileState:
    generation: int
    peak_mib: int | None
    samples: int


class AutoProfileStore:
    """Open short-lived connections so workers can share a local SQLite database.

    The caller supplies a stable signature covering physical device and runtime.
    Only its digest, the graph fingerprint and numeric measurements reach disk.
    """

    def __init__(self, directory: Path, runtime_signature: str, *,
                 margin_percent: int = DEFAULT_MARGIN_PERCENT, margin_mib: int = DEFAULT_MARGIN_MIB,
                 min_samples: int = DEFAULT_MIN_SAMPLES):
        if not isinstance(runtime_signature, str) or not runtime_signature.strip():
            raise ValueError("auto profiles require a physical GPU and runtime signature")
        for value, minimum in ((margin_percent, 0), (margin_mib, 0), (min_samples, 1)):
            if type(value) is not int or not minimum <= value <= _SQLITE_MAX:
                raise ValueError("invalid auto profile margin or minimum sample count")
        self.database = Path(directory) / PROFILE_DATABASE
        self.signature = hashlib.sha256(runtime_signature.encode("utf-8")).hexdigest()
        self.margin_percent = margin_percent
        self.margin_mib = margin_mib
        self.min_samples = min_samples
        self._initialized = False
        self._unavailable = False

    def _connect(self):
        if not self._initialized:
            self.database.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        db = sqlite3.connect(self.database, timeout=0.5)
        try:
            if not self._initialized:
                db.execute("""CREATE TABLE IF NOT EXISTS profiles (
                    signature TEXT NOT NULL, graph_key TEXT NOT NULL,
                    generation INTEGER NOT NULL DEFAULT 0 CHECK (generation >= 0),
                    samples INTEGER NOT NULL DEFAULT 0 CHECK (samples >= 0),
                    high_mib INTEGER NOT NULL DEFAULT 0 CHECK (high_mib >= 0),
                    floor_mib INTEGER NOT NULL DEFAULT 0 CHECK (floor_mib >= 0),
                    PRIMARY KEY (signature, graph_key)
                ) WITHOUT ROWID""")
                self._initialized = True
            return db
        except BaseException:
            db.close()
            raise

    def _disable(self, exc):
        if (getattr(exc, "sqlite_errorcode", 0) & 255) in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED):
            return  # A later request can retry. This decision gets no estimate.
        self._unavailable = True
        logging.warning("[ComfyUI-MGPU] Auto profile storage unavailable, using exclusive execution: %s", exc)

    def _usable(self, graph_key):
        return not self._unavailable and isinstance(graph_key, str) and _GRAPH_KEY.fullmatch(graph_key) is not None

    def lookup(self, graph_key: str) -> ProfileState | None:
        """Return an epoch for recording, with an estimate when enough samples exist."""
        if not self._usable(graph_key):
            return None
        try:
            with closing(self._connect()) as db:
                row = db.execute("SELECT generation, samples, high_mib, floor_mib FROM profiles "
                                 "WHERE signature = ? AND graph_key = ?", (self.signature, graph_key)).fetchone()
            if row is None:
                return ProfileState(0, None, 0)
            generation, samples, high, floor = row
            if any(type(value) is not int or value < 0 for value in row) or (samples and not high):
                raise ValueError("invalid auto profile record")
            peak = None
            if samples >= self.min_samples:
                padded = (max(high, floor) * (100 + self.margin_percent) + 99) // 100 + self.margin_mib
                if padded <= _SQLITE_MAX:
                    peak = padded
            return ProfileState(generation, peak, samples)
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._disable(exc)
            return None

    def record(self, graph_key: str, generation: int, observed_peak_mib: int) -> bool:
        """Accept a successful isolated observation only for the epoch it started in."""
        if (not self._usable(graph_key) or type(generation) is not int or not 0 <= generation <= _SQLITE_MAX
                or type(observed_peak_mib) is not int or not 0 < observed_peak_mib <= _SQLITE_MAX):
            return False
        key = (self.signature, graph_key)
        try:
            with closing(self._connect()) as db, db:
                db.execute("INSERT OR IGNORE INTO profiles (signature, graph_key) VALUES (?, ?)", key)
                changed = db.execute("UPDATE profiles SET samples = samples + 1, high_mib = MAX(high_mib, ?) "
                                     "WHERE signature = ? AND graph_key = ? AND generation = ?",
                                     (observed_peak_mib, *key, generation))
                return changed.rowcount == 1
        except (OSError, sqlite3.Error) as exc:
            self._disable(exc)
            return False

    def invalidate(self, graph_key: str, *, overlap: bool = False) -> bool:
        """Fence earlier observations on OOM and require fresh isolated samples.

        A paired OOM raises the reservation floor independently of measured peaks.
        An OOM can happen during the first run, before there is any profile row.
        """
        if not self._usable(graph_key):
            return False
        key = (self.signature, graph_key)
        try:
            with closing(self._connect()) as db, db:
                db.execute("INSERT OR IGNORE INTO profiles (signature, graph_key) VALUES (?, ?)", key)
                if overlap:
                    high, = db.execute("SELECT MAX(high_mib, floor_mib) FROM profiles "
                                       "WHERE signature = ? AND graph_key = ?", key).fetchone()
                    if type(high) is not int or high < 0:
                        raise ValueError("invalid auto profile reservation floor")
                    floor = min(_SQLITE_MAX, (high * 3 + 1) // 2)
                    db.execute("UPDATE profiles SET floor_mib = ? WHERE signature = ? AND graph_key = ?", (floor, *key))
                db.execute("UPDATE profiles SET generation = generation + 1, samples = 0 "
                           "WHERE signature = ? AND graph_key = ?", key)
            return True
        except (OSError, sqlite3.Error, ValueError) as exc:
            self._disable(exc)
            return False
