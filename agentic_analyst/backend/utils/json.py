"""Helpers for converting pandas/numpy values into strict JSON values."""
from __future__ import annotations

import math
from datetime import date, datetime
from typing import Any

import numpy as np
import pandas as pd


def clean_json(value: Any) -> Any:
    if value is None:
        return None

    if isinstance(value, (datetime, date, pd.Timestamp)):
        return value.isoformat()

    if isinstance(value, np.generic):
        value = value.item()

    if isinstance(value, float):
        return value if math.isfinite(value) else None

    if isinstance(value, dict):
        return {str(k): clean_json(v) for k, v in value.items()}

    if isinstance(value, np.ndarray):
        return [clean_json(v) for v in value.tolist()]

    if isinstance(value, (list, tuple, set)):
        return [clean_json(v) for v in value]

    if pd.isna(value) and not isinstance(value, (str, bytes, bool)):
        return None

    return value
