"""Small IO helpers for the derived JSON/CSV products.

The public release ships derived statistics only (no checkpoints, no raw
benchmark data).  These loaders keep the scripts independent of pandas.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable, Optional

__all__ = [
    "load_json",
    "load_json_dir",
    "load_csv",
    "write_csv",
]


def load_json(path) -> dict:
    """Load one JSON record."""
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def load_json_dir(path) -> list:
    """Load every ``*.json`` file in a directory, sorted by file name."""
    return [load_json(p) for p in sorted(Path(path).glob("*.json"))]


def _coerce(value: str):
    text = value.strip()
    if text == "":
        return None
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        return text


def load_csv(path, coerce: bool = True) -> list:
    """Load a CSV file into a list of dictionaries.

    With ``coerce=True`` numeric fields, booleans, and empty cells are
    converted; with ``coerce=False`` every value stays a string.
    """
    with open(path, "r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not coerce:
        return rows
    return [{k: _coerce(v) for k, v in row.items()} for row in rows]


def write_csv(path, rows: Iterable[dict], fieldnames: Optional[list] = None) -> None:
    """Write dictionaries to CSV, preserving ``fieldnames`` order."""
    rows = list(rows)
    if fieldnames is None:
        if not rows:
            raise ValueError("cannot infer fieldnames from an empty table")
        fieldnames = list(rows[0].keys())
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)