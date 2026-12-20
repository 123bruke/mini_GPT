import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import download_dataset


class DownloadDatasetTests(unittest.TestCase):
    def test_extracts_text_from_nested_api_records(self):
        response = {
            "message": {
                "items": [
                    {"title": "A study", "abstract": "Text from the abstract."},
                    {"title": "Another study", "abstract": "More text."},
                ]
            }
        }

        records = list(download_dataset.records_from_json(response))

        self.assertEqual(len(records), 2)
        self.assertEqual(download_dataset.text_from_record(records[0]), "A study Text from the abstract.")

    def test_extracts_archived_wet_text_and_structured_open_data(self):
        wet_record = (
            b"WARC/1.0\r\nWARC-Type: conversion\r\nContent-Type: text/plain\r\n\r\n"
            b"Archived public text.\r\n\r\n"
        )
        archived = list(
            download_dataset.parse_payload(
                gzip.compress(wet_record),
                "application/warc+gzip",
                "https://data.commoncrawl.org/example.wet.gz",
            )
        )
        world_bank_record = {
            "country": {"value": "Ethiopia"},
            "indicator": {"value": "Population"},
            "date": "2024",
            "value": 100,
        }

        self.assertEqual(archived[0]["text"], "Archived public text.")
        self.assertIn("Ethiopia", download_dataset.text_from_record(world_bank_record))

    def test_collection_persists_records_and_deduplicates_across_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "train.jsonl"
            records = iter(
                [
                    {"text": "A sample story."},
                    {"text": "  A   SAMPLE story.  "},
                ]
            )
            spec = {"name": "Test source", "kind": "json", "url": "https://example.org/api"}
            with patch("data_engine.collectors.dataset_loader.http_records", return_value=records):
                first_added = download_dataset.collect(
                    "test", spec, output, 0, "train", 1, 0, 0, 1, {}, None
                )
            with patch(
                "data_engine.collectors.dataset_loader.http_records",
                return_value=iter([{"text": "A sample story."}]),
            ):
                second_added = download_dataset.collect(
                    "test", spec, output, 0, "train", 1, 0, 0, 1, {}, None
                )

            saved_records = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(first_added, 1)
            self.assertEqual(second_added, 0)
            self.assertEqual(len(saved_records), 1)
            self.assertEqual(saved_records[0]["source"]["license"], "unknown")
            self.assertEqual(list(download_dataset.load_texts(output)), ["A sample story."])


if __name__ == "__main__":
    unittest.main()
