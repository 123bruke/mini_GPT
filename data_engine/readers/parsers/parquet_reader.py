"""Parquet batch iteration."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Iterator


def _parquet_module():
    try:
        import pyarrow.parquet as parquet
    except ImportError as exc:
        raise RuntimeError("Parquet input needs pyarrow; install it with: pip install pyarrow") from exc
    return parquet


def read_parquet_bytes(payload: bytes) -> Iterator[dict[str, Any]]:
    parquet = _parquet_module()
    table = parquet.read_table(io.BytesIO(payload))
    yield from table.to_pylist()


def read_parquet_file(path: Path) -> Iterator[dict[str, Any]]:
    parquet_file = _parquet_module().ParquetFile(path)
    for batch in parquet_file.iter_batches():
        yield from batch.to_pylist()
