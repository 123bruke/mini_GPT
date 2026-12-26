import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch
import zipfile

import data_reader
import download_dataset
from data_engine.collectors.api_collector import collect_api_records
from data_engine.collectors.web_crawler import crawl_site
from data_engine.processing.cleaner import clean_text
from data_engine.processing.language_detector import detect_language
from data_engine.processing.quality_filter import is_quality_document


class DataReaderTests(unittest.TestCase):
    def test_detects_html_from_bytes_and_extracts_page_metadata(self):
        payload = (
            b"<html><head><title>Page title</title>"
            b'<meta name="author" content="A. Writer">'
            b'<meta property="article:published_time" content="2026-01-02">'
            b'<meta name="license" content="CC-BY">'
            b"</head><body><p>Readable <b>page text</b>.</p>"
            b"<script>discard this</script></body></html>"
        )

        self.assertEqual(data_reader.FormatDetector.detect(payload), "html")
        raw_record = next(data_reader.parse_payload(payload))
        document = data_reader.SchemaNormalizer.normalize(raw_record, {"id": "web"})
        data_reader.DocumentValidator.validate(document)
        doc = document.as_dict() if hasattr(document, "as_dict") else document
        self.assertEqual(doc["content"]["title"], "Page title")
        self.assertEqual(doc["content"]["author"], "A. Writer")
        self.assertEqual(doc["source"]["license"], "CC-BY")
        self.assertIn("Readable page text.", doc["text"])
        self.assertNotIn("discard this", doc["text"])

    def test_reads_csv_and_xml_into_the_same_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            csv_path = Path(directory) / "articles.csv"
            csv_path.write_text(
                "title,author,date,license,content\nA title,Writer,2026-01-03,CC-BY,Article body\n",
                encoding="utf-8",
            )
            csv_document = next(data_reader.FileReader.read(csv_path))

        xml_payload = (
            b"<feed><entry><title>Feed title</title><author>Feed author</author>"
            b"<published>2026-01-04</published><summary>Feed description</summary>"
            b"</entry></feed>"
        )
        xml_record = next(data_reader.parse_payload(xml_payload, "application/atom+xml"))
        xml_document = data_reader.SchemaNormalizer.normalize(xml_record, {"id": "feed"})

        csv_doc = csv_document.as_dict() if hasattr(csv_document, "as_dict") else csv_document
        xml_doc = xml_document.as_dict() if hasattr(xml_document, "as_dict") else xml_document

        self.assertEqual(csv_doc["content"]["title"], "A title")
        self.assertEqual(csv_doc["content"]["author"], "Writer")
        self.assertEqual(csv_doc["source"]["license"], "CC-BY")
        self.assertEqual(xml_doc["content"]["title"], "Feed title")
        self.assertEqual(xml_doc["content"]["author"], "Feed author")
        self.assertEqual(xml_doc["content"]["date"], "2026-01-04")
        self.assertEqual(xml_doc["text"], "Feed title Feed description")

    def test_reads_json_shapes_and_rejects_invalid_documents(self):
        payload = json.dumps(
            {"results": [{"title": "First", "abstract": "One."}, {"title": "Second", "abstract": "Two."}]}
        ).encode("utf-8")
        records = list(data_reader.parse_payload(payload, "application/json"))
        documents = [
            data_reader.DocumentValidator.validate(data_reader.SchemaNormalizer.normalize(record))
            for record in records
        ]

        doc_dicts = [
            doc.as_dict() if hasattr(doc, "as_dict") else doc
            for doc in documents
        ]
        self.assertEqual([d["content"]["title"] for d in doc_dicts], ["First", "Second"])
        self.assertTrue(all(d["source"]["license"] == "unknown" for d in doc_dicts))
        self.assertEqual(
            data_reader.TextExtractor.extract(
                {"content": "<p>Formatted <b>HTML</b>.</p><script>not text</script>"}
            ),
            "Formatted HTML.",
        )
        with self.assertRaises(ValueError):
            data_reader.DocumentValidator.validate(
                {
                    "text": " ",
                    "schema_version": "1.0.0",
                    "document_id": "doc-1",
                    "source": {
                        "source_id": "id",
                        "source_name": "name",
                        "source_type": "dataset",
                        "source_url": "url",
                        "license": "unknown",
                        "collected_at": "now",
                    },
                    "content": {
                        "title": None,
                        "author": None,
                        "language": None,
                        "document_type": None,
                        "topics": [],
                    },
                    "statistics": {
                        "word_count": None,
                        "character_count": None,
                        "paragraph_count": None,
                    },
                    "processing": {
                        "pipeline_version": "1.0.0",
                        "processed_at": "2026-01-01T00:00:00",
                        "extraction_method": "normalizer",
                    },
                    "metadata": {},
                }
            )
        invalid_document = dict(doc_dicts[0])
        invalid_document["content"] = dict(invalid_document["content"])
        invalid_document["content"]["title"] = 42
        with self.assertRaisesRegex(ValueError, "string or null"):
            data_reader.DocumentValidator.validate(invalid_document)

    def test_detects_and_reads_docx_pdf_and_parquet(self):
        docx_buffer = io.BytesIO()
        with zipfile.ZipFile(docx_buffer, "w") as archive:
            archive.writestr(
                "word/document.xml",
                '<w:document xmlns:w="urn:word"><w:body><w:p><w:t>Hello document.</w:t>'
                "</w:p></w:body></w:document>",
            )
            archive.writestr(
                "docProps/core.xml",
                '<core xmlns:dc="urn:dc"><dc:title>DOCX title</dc:title>'
                "<dc:creator>DOCX author</dc:creator></core>",
            )
        docx_payload = docx_buffer.getvalue()
        docx_record = next(data_reader.parse_payload(docx_payload, filename="sample.docx"))

        class FakePdfReader:
            metadata = {"/Title": "PDF title", "/Author": "PDF author", "/CreationDate": "2026"}

            def __init__(self, _payload):
                self.pages = [types.SimpleNamespace(extract_text=lambda: "PDF body")]

        fake_pypdf = types.ModuleType("pypdf")
        fake_pypdf.PdfReader = FakePdfReader
        with patch.dict(sys.modules, {"pypdf": fake_pypdf}):
            pdf_record = next(data_reader.parse_payload(b"%PDF-1.7", filename="sample.pdf"))

        fake_parquet_module = types.ModuleType("pyarrow.parquet")
        fake_parquet_module.read_table = lambda _payload: types.SimpleNamespace(
            to_pylist=lambda: [{"title": "Parquet title", "text": "Parquet body"}]
        )
        fake_pyarrow = types.ModuleType("pyarrow")
        fake_pyarrow.__path__ = []
        fake_pyarrow.parquet = fake_parquet_module
        with patch.dict(
            sys.modules,
            {"pyarrow": fake_pyarrow, "pyarrow.parquet": fake_parquet_module},
        ):
            parquet_record = next(data_reader.parse_payload(b"PAR1data", filename="sample.parquet"))

        self.assertEqual(data_reader.FormatDetector.detect(docx_payload, "sample.docx"), "docx")
        self.assertEqual(data_reader.text_from_record(docx_record), "DOCX title Hello document.")
        self.assertEqual(data_reader.MetadataExtractor.extract(docx_record)["author"], "DOCX author")
        self.assertEqual(data_reader.text_from_record(pdf_record), "PDF title PDF body")
        self.assertEqual(data_reader.MetadataExtractor.extract(pdf_record)["author"], "PDF author")
        self.assertEqual(data_reader.FormatDetector.detect(b"PAR1data"), "parquet")
        self.assertEqual(data_reader.text_from_record(parquet_record), "Parquet title Parquet body")

    def test_huggingface_reader_streams_normalized_documents(self):
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = lambda dataset_id, split, streaming: [
            {"title": "Story title", "text": "Story body", "author": "Writer"}
        ]
        with patch.dict(sys.modules, {"datasets": fake_datasets}):
            document = next(
                data_reader.DataReader.read_huggingface(
                    "sample/dataset",
                    source={"id": "sample", "name": "Sample dataset"},
                    limit=1,
                )
            )

        self.assertEqual(document["text"], "Story title Story body")
        self.assertEqual(document["source"]["source_id"], "sample")
        self.assertEqual(document["content"]["author"], "Writer")
        self.assertTrue(document["source"]["collected_at"])

    def test_api_pagination_and_robots_aware_site_crawl(self):
        class FakeApiClient:
            def get(self, url, _headers=None):
                from urllib.parse import parse_qs, urlparse

                page = parse_qs(urlparse(url).query).get("page", ["1"])[0]
                payload = json.dumps(
                    {"results": [{"title": f"Page {page}", "abstract": "API text."}]}
                ).encode("utf-8")
                return payload, "application/json", url

        api_records = list(
            collect_api_records(
                {
                    "kind": "json",
                    "url": "https://api.example.test/search",
                    "page_parameter": "page",
                },
                FakeApiClient(),
                pages=2,
            )
        )

        class FakeWebClient:
            def get(self, url, _headers=None):
                if url.endswith("/robots.txt"):
                    return b"User-agent: *\nAllow: /\n", "text/plain", url
                if url.endswith("/article"):
                    payload = b"<html><head><title>Article</title></head><body>Article body.</body></html>"
                else:
                    payload = b'<html><body>Index body.<a href="/article">article</a></body></html>'
                return payload, "text/html", url

        web_records = list(
            crawl_site("https://site.example.test/", FakeWebClient(), pages=2)
        )

        self.assertEqual(len(api_records), 2)
        self.assertEqual(api_records[1]["title"], "Page 2")
        self.assertEqual(len(web_records), 2)
        self.assertEqual(web_records[1]["title"], "Article")

    def test_optional_processing_helpers(self):
        self.assertEqual(clean_text("  clean   this text . "), "clean this text.")
        result = detect_language("The model is learning.")
        self.assertEqual(result.language, "en")
        result = detect_language("የአማርኛ ጽሑፍ")
        self.assertIn(result.language, ["am", "und"])
        self.assertFalse(is_quality_document({"text": "short"}))
        self.assertTrue(is_quality_document({"text": "This is a sufficiently long sample document."}))

    def test_local_file_collection_and_training_reader_share_validated_schema(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.jsonl"
            source.write_text(
                json.dumps(
                    {
                        "text": "Training text.",
                        "title": "Sample",
                        "author": "Writer",
                        "date": "2026-01-05",
                        "license": "CC-BY",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            output = root / "output" / "train.jsonl"

            result = download_dataset.main(
                ["--input-file", str(source), "--output", str(output)]
            )
            document = next(download_dataset.load_training_data(output))

        self.assertEqual(result, 0)
        self.assertEqual(document["text"], "Sample Training text.")
        self.assertEqual(document["content"]["title"], "Sample")
        self.assertEqual(document["content"]["author"], "Writer")
        self.assertEqual(document["source"]["license"], "CC-BY")
        self.assertEqual(document["source"]["source_id"], "local-file")


if __name__ == "__main__":
    unittest.main()
