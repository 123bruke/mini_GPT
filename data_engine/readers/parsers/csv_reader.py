"""CSV rows as source records."""

from __future__ import annotations

import csv
import io
from typing import Any, Iterator


def read_csv(payload: bytes) -> Iterator[dict[str, Any]]:
    text = payload.decode("utf-8-sig", errors="replace")
    yield from csv.DictReader(io.StringIO(text))
