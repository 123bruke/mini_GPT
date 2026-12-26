"""Quick extractor self-check (not a formal pytest)."""
from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

from data_engine.readers.extractors import (
    JsonExtractor,
    JsonlExtractor,
    CsvExtractor,
    HtmlExtractor,
    PdfExtractor,
    DocxExtractor,
    XmlExtractor,
    MarkdownExtractor,
    TextExtractor,
    default_registry,
    extract_records,
)


def test_json():
    payload = json.dumps({"text": "hello world", "url": "https://example.com", "title": "Hi"}).encode()
    recs = list(JsonExtractor().extract(payload, "doc.json"))
    assert len(recs) == 1
    assert recs[0].text.strip().endswith("hello world")
    assert recs[0].extraction_method == "json"
    assert recs[0].original_record_id == "https://example.com"
    print("json ok")


def test_jsonl():
    payload = "\n".join([
        json.dumps({"text": "line one", "id": "a"}),
        json.dumps({"text": "line two", "id": "b"}),
    ]).encode()
    recs = list(JsonlExtractor().extract(payload, "doc.jsonl"))
    assert len(recs) == 2
    assert recs[0].metadata["jsonl_line"] == 1
    assert recs[1].metadata["jsonl_line"] == 2
    print("jsonl ok")


def test_csv():
    payload = "id,text,title\n1,hello world,Hi\n".encode()
    recs = list(CsvExtractor().extract(payload, "doc.csv"))
    assert len(recs) == 1
    assert recs[0].text.strip().endswith("hello world")
    assert recs[0].title == "Hi"
    print("csv ok")


def test_html():
    payload = b"<html><head><title>Page</title></head><body><p>Hello world.</p></body></html>"
    recs = list(HtmlExtractor().extract(payload, "page.html"))
    assert len(recs) == 1
    assert recs[0].text.strip().endswith("Hello world.")
    assert recs[0].extraction_method == "html"
    print("html ok")


def test_markdown():
    payload = b"# Title\n\nHello **world**.\n"
    recs = list(MarkdownExtractor().extract(payload, "doc.md"))
    assert len(recs) == 1
    assert recs[0].title == "Title"
    assert "world" in recs[0].text
    print("markdown ok")


def test_xml_atom():
    payload = b"""<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <title>Entry</title>
    <link href="https://example.com/e"/>
    <content>Hello atom.</content>
  </entry>
</feed>"""
    recs = list(XmlExtractor().extract(payload, "feed.xml", "application/atom+xml"))
    assert len(recs) == 1
    assert recs[0].title == "Entry"
    assert recs[0].text.strip().endswith("Hello atom.")
    print("xml ok")


def test_docx():
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", '<?xml version="1.0"?>'
                    '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
                    '<w:body><w:p><w:r><w:t>Hello docx.</w:t></w:r></w:p></w:body></w:document>')
    payload = buf.getvalue()
    recs = list(DocxExtractor().extract(payload, "doc.docx"))
    assert len(recs) == 1
    assert recs[0].text.strip() == "Hello docx."
    print("docx ok")


def test_text():
    payload = b"hello world\n"
    recs = list(TextExtractor().extract(payload, "notes.txt"))
    assert len(recs) == 1
    assert recs[0].text == "hello world"
    print("text ok")


def test_registry_dispatch():
    payloads = [
        (b'{"text":"hi"}', "a.json", "json"),
        (b'{"text":"hi"}', "a.jsonl", "jsonl"),
        (b"id,text\n1,hi", "a.csv", "csv"),
        (b"<html><body>hi</body></html>", "a.html", "html"),
        (b"# hi\n\nhi\n", "a.md", "markdown"),
        (b"<?xml version='1.0'?><r><entry><title>Hi</title><content>hi</content></entry></r>", "a.xml", "xml"),
        (b"hi\n", "a.txt", "text"),
    ]
    for payload, filename, expected_name in payloads:
        recs = list(extract_records(payload, filename))
        assert recs, f"no record for {filename}"
        assert recs[0].extraction_method.startswith(expected_name), f"{filename} -> {recs[0].extraction_method} != {expected_name}"
    print("registry dispatch ok")


if __name__ == "__main__":
    for fn in [test_json, test_jsonl, test_csv, test_html, test_markdown, test_xml_atom, test_docx, test_text, test_registry_dispatch]:
        fn()
    print("ALL EXTRACTOR CHECKS PASSED")
