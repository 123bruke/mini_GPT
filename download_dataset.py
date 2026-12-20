"""Collect public text sources into a deduplicated JSONL training corpus."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import html
from html.parser import HTMLParser
import io
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qsl, quote, urlencode, urljoin, urlparse, urlunparse
from urllib.robotparser import RobotFileParser
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET
import zipfile


LOGGER = logging.getLogger("data_collector")
USER_AGENT = "GPTDataCollector/1.0 (respectful public-data collection)"
TEXT_FIELDS = (
    "title",
    "text",
    "content",
    "abstract",
    "summary",
    "description",
    "extract",
    "snippet",
    "notes",
)

# Public endpoints from the project source list. Add or override entries in
# sources.json without changing the collector.
BUILTIN_SOURCES: dict[str, dict[str, Any]] = {
    "huggingface": {"name": "Hugging Face Datasets", "kind": "huggingface"},
    "tiny-stories": {"name": "TinyStories", "kind": "huggingface", "dataset": "roneneldan/TinyStories"},
    "fineweb": {"name": "FineWeb", "kind": "huggingface", "dataset": "HuggingFaceFW/fineweb"},
    "fineweb-2": {"name": "FineWeb2", "kind": "huggingface", "dataset": "HuggingFaceFW/fineweb-2"},
    "culturax": {"name": "CulturaX", "kind": "huggingface", "dataset": "uonlp/CulturaX"},
    "wikitext": {"name": "WikiText", "kind": "huggingface", "dataset": "Salesforce/wikitext"},
    "dolma": {"name": "Dolma", "kind": "huggingface", "dataset": "allenai/dolma"},
    "wikipedia": {"name": "Wikipedia", "kind": "mediawiki", "url": "https://en.wikipedia.org/w/api.php"},
    "wiktionary": {"name": "Wiktionary", "kind": "mediawiki", "url": "https://en.wiktionary.org/w/api.php"},
    "wikibooks": {"name": "Wikibooks", "kind": "mediawiki", "url": "https://en.wikibooks.org/w/api.php"},
    "openalex": {
        "name": "OpenAlex",
        "kind": "json",
        "url": "https://api.openalex.org/works",
        "page_parameter": "page",
        "params": {"per-page": "100"},
    },
    "arxiv": {"name": "arXiv", "kind": "atom", "url": "https://export.arxiv.org/api/query"},
    "crossref": {
        "name": "Crossref",
        "kind": "json",
        "url": "https://api.crossref.org/works",
        "page_parameter": "offset",
        "page_step": 100,
        "start_page": 0,
        "params": {"rows": "100"},
    },
    "semantic-scholar": {
        "name": "Semantic Scholar",
        "kind": "json",
        "url": "https://api.semanticscholar.org/graph/v1/paper/search",
        "page_parameter": "offset",
        "page_step": 100,
        "params": {"limit": "100", "fields": "title,abstract,url,year"},
    },
    "europe-pmc": {
        "name": "Europe PMC",
        "kind": "json",
        "url": "https://www.ebi.ac.uk/europepmc/webservices/rest/search",
        "page_parameter": "page",
        "params": {"pageSize": "100"},
    },
    "gutenberg": {"name": "Project Gutenberg", "kind": "json", "url": "https://gutendex.com/books/"},
    "internet-archive": {
        "name": "Internet Archive",
        "kind": "json",
        "url": "https://archive.org/advancedsearch.php",
    },
    "common-crawl": {"name": "Common Crawl", "kind": "commoncrawl", "url": "https://index.commoncrawl.org/"},
    "bbc-news": {"name": "BBC News RSS", "kind": "rss", "url": "https://feeds.bbci.co.uk/news/rss.xml"},
    "guardian": {
        "name": "The Guardian Open Platform",
        "kind": "json",
        "url": "https://content.guardianapis.com/search",
        "api_key_env": "GUARDIAN_API_KEY",
        "api_key_parameter": "api-key",
    },
    "data-gov": {
        "name": "Data.gov",
        "kind": "json",
        "url": "https://catalog.data.gov/api/3/action/package_search",
        "page_parameter": "start",
        "page_step": 10,
        "start_page": 0,
        "params": {"rows": "10"},
    },
    "world-bank": {"name": "World Bank Open Data", "kind": "json", "url": "https://api.worldbank.org/v2/"},
    "un-data": {"name": "UN Data", "kind": "html", "url": "https://data.un.org"},
    "ethiopian-statistics": {
        "name": "Ethiopian Statistics Service",
        "kind": "html",
        "url": "https://www.statsethiopia.gov.et",
    },
    "ethiopian-government": {
        "name": "Ethiopian Government Portal",
        "kind": "html",
        "url": "https://www.ethiopia.gov.et",
    },
    "african-development-bank": {
        "name": "African Development Bank",
        "kind": "html",
        "url": "https://www.afdb.org",
    },
}


class PageParser(HTMLParser):
    """Extract readable page text and same-page links without extra packages."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.links: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in {"script", "style", "noscript", "svg"}:
            self._skip_depth += 1
        if tag == "a":
            href = dict(attrs).get("href")
            if href:
                self.links.append(href)

    def handle_endtag(self, tag: str) -> None:
        if tag in {"script", "style", "noscript", "svg"} and self._skip_depth:
            self._skip_depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._skip_depth:
            text = data.strip()
            if text:
                self.parts.append(text)


def normalize_text(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    value = html.unescape(value)
    return re.sub(r"\s+", " ", value).strip()


def records_from_json(value: Any) -> Iterator[dict[str, Any]]:
    """Yield dictionary records from common API response shapes."""
    if isinstance(value, list):
        for item in value:
            yield from records_from_json(item)
    elif isinstance(value, dict):
        for key in ("results", "items", "data", "works", "articles", "docs"):
            items = value.get(key)
            if isinstance(items, list):
                for item in items:
                    if isinstance(item, dict):
                        yield item
                return
        if not any(isinstance(value.get(field), str) for field in TEXT_FIELDS):
            for item in value.values():
                if isinstance(item, (dict, list)):
                    yield from records_from_json(item)
            return
        yield value


def text_from_record(record: dict[str, Any]) -> str:
    parts: list[str] = []
    for field in TEXT_FIELDS:
        value = record.get(field)
        if isinstance(value, str):
            parts.append(value)
    # OpenAlex stores abstracts as token-position dictionaries.
    inverted = record.get("abstract_inverted_index")
    if isinstance(inverted, dict):
        words: list[tuple[int, str]] = []
        for word, positions in inverted.items():
            if isinstance(positions, list):
                words.extend((position, word) for position in positions if isinstance(position, int))
        if words:
            parts.append(" ".join(word for _, word in sorted(words)))
    if not parts:
        ignored_keys = {"id", "url", "links", "license", "source", "doi"}

        def scalar_values(value: Any, key: str = "") -> Iterator[str]:
            if key.lower() in ignored_keys:
                return
            if isinstance(value, dict):
                for child_key, child in value.items():
                    yield from scalar_values(child, str(child_key))
            elif isinstance(value, list):
                for child in value:
                    yield from scalar_values(child, key)
            elif isinstance(value, (str, int, float)) and not isinstance(value, bool):
                text = normalize_text(str(value))
                if text and not text.startswith(("http://", "https://")):
                    yield text

        parts.extend(scalar_values(record))
    return normalize_text(" ".join(parts))


def parse_payload(payload: bytes, content_type: str, url: str) -> Iterator[dict[str, Any]]:
    """Decode supported web/download formats into metadata-bearing records."""
    media_type = content_type.split(";", 1)[0].strip().lower()
    path = urlparse(url).path.lower()

    if media_type in {"application/pdf"} or path.endswith(".pdf"):
        try:
            from pypdf import PdfReader
        except ImportError as exc:
            raise RuntimeError("PDF input needs pypdf; install it with: pip install pypdf") from exc
        reader = PdfReader(io.BytesIO(payload))
        text = "\n".join(page.extract_text() or "" for page in reader.pages)
        if normalize_text(text):
            yield {"text": normalize_text(text), "url": url}
        return

    if path.endswith(".docx") or "wordprocessingml" in media_type:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            document = ET.fromstring(archive.read("word/document.xml"))
        text = " ".join(node.text or "" for node in document.iter() if node.tag.endswith("}t"))
        if normalize_text(text):
            yield {"text": normalize_text(text), "url": url}
        return

    if path.endswith(".parquet") or "parquet" in media_type:
        try:
            import pyarrow.parquet as parquet
        except ImportError as exc:
            raise RuntimeError("Parquet input needs pyarrow; install it with: pip install pyarrow") from exc
        table = parquet.read_table(io.BytesIO(payload))
        for record in table.to_pylist():
            if text_from_record(record):
                yield record
        return

    if path.endswith((".warc.gz", ".wet.gz", ".warc", ".wet")) or media_type in {
        "application/warc",
        "application/warc+gzip",
    }:
        decoded_bytes = gzip.decompress(payload) if path.endswith((".warc.gz", ".wet.gz")) else payload
        decoded = decoded_bytes.decode("utf-8", errors="replace")
        for block in re.split(r"(?=WARC/1\.0)", decoded):
            is_conversion = "WARC-Type: conversion" in block
            is_response = "WARC-Type: response" in block
            if not (is_conversion or is_response or path.endswith((".wet.gz", ".wet"))):
                continue
            body = re.split(r"\r?\n\r?\n", block, maxsplit=1)[-1]
            if is_response:
                body = re.split(r"\r?\n\r?\n", body, maxsplit=1)[-1]
            if is_response and "html" in block.lower():
                parser = PageParser()
                parser.feed(body)
                text = normalize_text(" ".join(parser.parts))
            else:
                text = normalize_text(body)
            if text:
                yield {"text": text, "url": url}
        return

    text_payload = payload.decode("utf-8-sig", errors="replace")
    if "json" in media_type or path.endswith((".json", ".jsonl")):
        if path.endswith(".jsonl"):
            for line in text_payload.splitlines():
                if line.strip():
                    item = json.loads(line)
                    if isinstance(item, dict):
                        yield item
            return
        yield from records_from_json(json.loads(text_payload))
        return

    if "xml" in media_type or "rss" in media_type or path.endswith((".xml", ".rss", ".atom")):
        root = ET.fromstring(text_payload)
        for entry in root.iter():
            if entry.tag.split("}")[-1].lower() in {"item", "entry"}:
                record: dict[str, Any] = {}
                for child in entry:
                    key = child.tag.split("}")[-1].lower()
                    value = "".join(child.itertext()).strip()
                    if key == "link" and not value:
                        value = child.attrib.get("href", "")
                    if value:
                        record[key] = value
                if text_from_record(record):
                    yield record
        return

    if "html" in media_type or path.endswith((".html", ".htm")):
        parser = PageParser()
        parser.feed(text_payload)
        text = normalize_text(" ".join(parser.parts))
        if text:
            yield {"text": text, "url": url}
        return

    if "csv" in media_type or path.endswith(".csv"):
        reader = csv.DictReader(io.StringIO(text_payload))
        for record in reader:
            if text_from_record(record):
                yield dict(record)
        return

    text = normalize_text(text_payload)
    if text:
        yield {"text": text, "url": url}


class HttpClient:
    def __init__(self, delay: float, retries: int, timeout: float) -> None:
        self.delay = max(0.0, delay)
        self.retries = max(0, retries)
        self.timeout = timeout
        self._last_request: dict[str, float] = {}

    def request(
        self,
        method: str,
        url: str,
        headers: dict[str, str] | None = None,
        data: bytes | None = None,
    ) -> tuple[bytes, str, str]:
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname:
            raise ValueError(f"Only public HTTP(S) URLs are supported: {url}")
        host = parsed.hostname.lower()
        for attempt in range(self.retries + 1):
            elapsed = time.monotonic() - self._last_request.get(host, 0)
            if elapsed < self.delay:
                time.sleep(self.delay - elapsed)
            request = Request(
                url,
                data=data,
                headers={"User-Agent": USER_AGENT, **(headers or {})},
                method=method,
            )
            try:
                with urlopen(request, timeout=self.timeout) as response:
                    result = (response.read(), response.headers.get("Content-Type", ""), response.geturl())
                self._last_request[host] = time.monotonic()
                return result
            except HTTPError as exc:
                self._last_request[host] = time.monotonic()
                if exc.code not in {408, 425, 429, 500, 502, 503, 504} or attempt == self.retries:
                    raise
                retry_after = exc.headers.get("Retry-After")
                try:
                    wait = float(retry_after) if retry_after else 2**attempt
                except ValueError:
                    try:
                        wait = max(0.0, (parsedate_to_datetime(retry_after) - datetime.now(timezone.utc)).total_seconds())
                    except (TypeError, ValueError):
                        wait = 2**attempt
                time.sleep(min(wait, 60.0))
            except URLError:
                self._last_request[host] = time.monotonic()
                if attempt == self.retries:
                    raise
                time.sleep(min(2**attempt, 60.0))
        raise RuntimeError(f"Could not fetch {url}")

    def get(self, url: str, headers: dict[str, str] | None = None) -> tuple[bytes, str, str]:
        return self.request("GET", url, headers)


def add_query_params(url: str, params: dict[str, str]) -> str:
    parsed = urlparse(url)
    query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    query.update(params)
    return urlunparse(parsed._replace(query=urlencode(query)))


def api_key_headers(spec: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    headers: dict[str, str] = {}
    params: dict[str, str] = {}
    env_name = spec.get("api_key_env")
    if env_name:
        key = os.environ.get(env_name)
        if not key:
            raise ValueError(f"Set the {env_name} environment variable to use this source.")
        if spec.get("api_key_parameter"):
            params[str(spec["api_key_parameter"])] = key
        else:
            headers[str(spec.get("api_key_header", "Authorization"))] = (
                f"Bearer {key}" if spec.get("api_key_header", "Authorization").lower() == "authorization" else key
            )
    return headers, params


def http_records(
    spec: dict[str, Any],
    client: HttpClient,
    params: dict[str, str],
    pages: int,
    graphql_query: str | None = None,
) -> Iterator[dict[str, Any]]:
    kind = str(spec["kind"])
    url = str(spec["url"])
    headers, auth_params = api_key_headers(spec)
    params = {**spec.get("params", {}), **params, **auth_params}

    if kind == "mediawiki":
        query = {
            "action": "query",
            "generator": "allpages",
            "gaplimit": "max",
            "prop": "extracts",
            "explaintext": "1",
            "format": "json",
            "formatversion": "2",
            **params,
        }
        for _ in range(pages):
            body, _, final_url = client.get(add_query_params(url, query), headers)
            response = json.loads(body)
            pages_data = response.get("query", {}).get("pages", [])
            for page in pages_data:
                if isinstance(page, dict) and page.get("extract"):
                    title = quote(str(page.get("title", "")).replace(" ", "_"))
                    host = urlparse(final_url).hostname
                    yield {
                        **page,
                        "text": page["extract"],
                        "url": f"https://{host}/wiki/{title}",
                    }
            continuation = response.get("continue")
            if not isinstance(continuation, dict):
                return
            query.update({str(key): str(value) for key, value in continuation.items()})
        return

    if kind == "commoncrawl":
        index_name = params.pop("index", None)
        if index_name:
            index_url = urljoin(url.rstrip("/") + "/", f"{index_name}-index")
        elif urlparse(url).path.rstrip("/").endswith("-index"):
            index_url = url
        else:
            raise ValueError("Common Crawl needs --param index=CC-MAIN-... or a direct index URL.")
        if not params.get("url"):
            raise ValueError("Common Crawl needs --param url=example.org/* to search its index.")
        query = {**params, "output": "json"}
        index_body, _, _ = client.get(add_query_params(index_url, query), headers)
        matches = 0
        for line in index_body.decode("utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            match = json.loads(line)
            filename = match.get("filename")
            offset = int(match.get("offset", -1))
            length = int(match.get("length", 0))
            if not isinstance(filename, str) or offset < 0 or length <= 0:
                continue
            archive_url = urljoin("https://data.commoncrawl.org/", filename.lstrip("/"))
            archive_body, content_type, final_url = client.get(
                archive_url,
                {"Range": f"bytes={offset}-{offset + length - 1}"},
            )
            yield from parse_payload(archive_body, content_type or "application/warc+gzip", final_url)
            matches += 1
            if matches >= pages:
                return
        return

    if kind == "graphql":
        if not graphql_query:
            raise ValueError("GraphQL sources require --graphql-query.")
        body = json.dumps({"query": graphql_query, "variables": params}).encode("utf-8")
        response_body, _, _ = client.request(
            "POST",
            url,
            {"Content-Type": "application/json", **headers},
            body,
        )
        payload = json.loads(response_body.decode("utf-8"))
        yield from records_from_json(payload)
        return

    if kind in {"html", "sitemap"}:
        queue = [url]
        seen: set[str] = set()
        robots: dict[str, RobotFileParser] = {}
        base_host = urlparse(url).hostname
        while queue and len(seen) < pages:
            current = queue.pop(0)
            if current in seen:
                continue
            parsed = urlparse(current)
            if parsed.hostname != base_host:
                continue
            robots_url = f"{parsed.scheme}://{parsed.netloc}/robots.txt"
            if robots_url not in robots:
                parser = RobotFileParser(robots_url)
                try:
                    robots_payload, _, _ = client.get(robots_url)
                    parser.parse(robots_payload.decode("utf-8", errors="replace").splitlines())
                except (HTTPError, URLError):
                    LOGGER.warning("Could not read robots.txt at %s; skipping crawl", robots_url)
                    continue
                robots[robots_url] = parser
            if not robots[robots_url].can_fetch(USER_AGENT, current):
                LOGGER.info("Skipping robots.txt-disallowed URL: %s", current)
                seen.add(current)
                continue
            payload, content_type, final_url = client.get(current, headers)
            seen.add(current)
            if kind == "sitemap":
                root = ET.fromstring(payload)
                for node in root.iter():
                    if node.tag.split("}")[-1] == "loc" and node.text:
                        queue.append(node.text.strip())
            else:
                parser = PageParser()
                parser.feed(payload.decode("utf-8", errors="replace"))
                text = normalize_text(" ".join(parser.parts))
                if text:
                    yield {"text": text, "url": final_url}
                for link in parser.links:
                    absolute = urljoin(final_url, link).split("#", 1)[0]
                    if urlparse(absolute).hostname == base_host and absolute not in seen:
                        queue.append(absolute)
        return

    if kind in {"rss", "atom"}:
        payload, content_type, final_url = client.get(url, headers)
        yield from parse_payload(payload, content_type or "application/xml", final_url)
        return

    if kind == "file":
        payload, content_type, final_url = client.get(url, headers)
        yield from parse_payload(payload, content_type, final_url)
        return

    if kind != "json":
        raise ValueError(f"Unsupported source kind: {kind}")

    page_param = spec.get("page_parameter")
    start_page = int(spec.get("start_page", 1))
    page_step = int(spec.get("page_step", 1))
    next_url: str | None = None
    for page in range(start_page, start_page + pages):
        query = dict(params)
        if page_param:
            query[str(page_param)] = str(start_page + (page - start_page) * page_step)
        page_url = next_url or add_query_params(url, query)
        payload, content_type, final_url = client.get(page_url, headers)
        response = json.loads(payload.decode("utf-8"))
        records = list(records_from_json(response))
        if not records:
            records = list(parse_payload(payload, content_type or "application/json", final_url))
        for record in records:
            yield record
        next_value = response.get("next") if isinstance(response, dict) else None
        next_url = next_value if isinstance(next_value, str) and next_value else None
        if not page_param and not next_url:
            return


def huggingface_records(spec: dict[str, Any], split: str, limit: int) -> Iterator[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Hugging Face sources need datasets; install it with: pip install -r requirements.txt") from exc
    dataset = load_dataset(str(spec["dataset"]), split=split, streaming=True)
    count = 0
    for item in dataset:
        if not isinstance(item, dict):
            continue
        text = text_from_record(item)
        if text:
            yield {**item, "text": text}
            count += 1
            if limit and count >= limit:
                return


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_text(text).casefold().encode("utf-8")).hexdigest()


def collect(
    source_id: str,
    spec: dict[str, Any],
    output: Path,
    limit: int,
    split: str,
    pages: int,
    delay: float,
    retries: int,
    timeout: float,
    params: dict[str, str],
    graphql_query: str | None,
) -> int:
    output.parent.mkdir(parents=True, exist_ok=True)
    state_path = output.with_suffix(output.suffix + ".sqlite3")
    connection = sqlite3.connect(state_path)
    connection.execute(
        "CREATE TABLE IF NOT EXISTS records (content_hash TEXT PRIMARY KEY, payload TEXT NOT NULL)"
    )
    connection.commit()
    client = HttpClient(delay, retries, timeout)
    if spec["kind"] == "huggingface":
        source_records = huggingface_records(spec, split, limit)
    else:
        source_records = http_records(spec, client, params, pages, graphql_query)

    added = 0
    examined = 0
    try:
        for record in source_records:
            text = text_from_record(record)
            if not text:
                continue
            examined += 1
            if limit and examined > limit:
                break
            digest = content_hash(text)
            metadata = {
                key: value
                for key, value in record.items()
                if key not in {"text", "content", "abstract", "summary", "description", "extract"}
                and isinstance(value, (str, int, float, bool, type(None)))
            }
            row = {
                "text": text,
                "source": {
                    "id": source_id,
                    "name": spec.get("name", source_id),
                    "url": spec.get("url", spec.get("dataset", "")),
                    "license": spec.get("license", "unknown"),
                    "collected_at": datetime.now(timezone.utc).isoformat(),
                },
                "metadata": metadata,
            }
            cursor = connection.execute(
                "INSERT OR IGNORE INTO records (content_hash, payload) VALUES (?, ?)",
                (digest, json.dumps(row, ensure_ascii=False)),
            )
            if cursor.rowcount:
                added += 1
        connection.commit()
        export_jsonl(connection, output)
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
    LOGGER.info("Added %d new records; checked %d records.", added, examined)
    return added


def export_jsonl(connection: sqlite3.Connection, output: Path) -> None:
    """Rewrite the JSONL view atomically from the persistent dedupe database."""
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            "w", encoding="utf-8", newline="\n", dir=output.parent, delete=False
        ) as temporary:
            temporary_path = temporary.name
            for (payload,) in connection.execute("SELECT payload FROM records ORDER BY rowid"):
                temporary.write(payload + "\n")
        os.replace(temporary_path, output)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def load_training_data(path: Path) -> Iterator[dict[str, Any]]:
    """Stream JSONL records written by this collector for a training pipeline."""
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}: {exc.msg}") from exc
            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                raise ValueError(f"Expected a JSON object with a text field at {path}:{line_number}.")
            yield record


def load_texts(path: Path) -> Iterator[str]:
    """Yield only the text values for tokenizers and model-training code."""
    for record in load_training_data(path):
        yield record["text"]


def load_catalog(path: Path) -> dict[str, dict[str, Any]]:
    catalog = dict(BUILTIN_SOURCES)
    if path.exists():
        with path.open(encoding="utf-8") as file:
            custom = json.load(file)
        if not isinstance(custom, dict):
            raise ValueError(f"Source catalog must be a JSON object: {path}")
        for source_id, spec in custom.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Source {source_id!r} must have an object definition.")
            catalog[source_id] = spec
    return catalog


def parse_params(values: list[str]) -> dict[str, str]:
    result: dict[str, str] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected --param KEY=VALUE, got: {value}")
        key, item = value.split("=", 1)
        if not key:
            raise ValueError("--param keys cannot be empty.")
        result[key] = item
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", default="tiny-stories", help="Source id; use --list-sources to see choices.")
    parser.add_argument("--list-sources", action="store_true", help="Print built-in and custom source ids.")
    parser.add_argument("--catalog", type=Path, default=Path(__file__).with_name("sources.json"))
    parser.add_argument("--url", help="Override the source URL for a custom public HTTP(S) source.")
    parser.add_argument(
        "--kind",
        choices=("huggingface", "json", "rss", "atom", "mediawiki", "html", "sitemap", "file", "graphql", "commoncrawl"),
    )
    parser.add_argument("--dataset", help="Hugging Face dataset id when using --kind huggingface.")
    parser.add_argument("--license", default=None, help="Record a verified license; unknown stays unknown.")
    parser.add_argument("--output", type=Path, default=Path("data/processed/train.jsonl"))
    parser.add_argument("--limit", type=int, default=5000, help="Maximum records to examine from this run; 0 means no limit.")
    parser.add_argument("--split", default="train", help="Hugging Face dataset split.")
    parser.add_argument("--pages", type=int, default=1, help="Maximum API pages or HTML pages to request.")
    parser.add_argument("--page-parameter", help="Pagination query parameter, e.g. page or offset.")
    parser.add_argument("--param", action="append", default=[], metavar="KEY=VALUE", help="Repeat to add API query parameters.")
    parser.add_argument("--graphql-query", help="GraphQL query string for --kind graphql.")
    parser.add_argument("--delay", type=float, default=1.0, help="Minimum seconds between requests to a host.")
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s: %(message)s",
    )

    try:
        catalog = load_catalog(args.catalog)
        if args.list_sources:
            for source_id, spec in sorted(catalog.items()):
                print(f"{source_id:25} {spec.get('name', source_id)} [{spec.get('kind', 'unknown')}]")
            return 0
        if args.limit < 0 or args.pages < 1 or args.timeout <= 0 or args.retries < 0:
            raise ValueError("--limit/retries must be non-negative, pages must be positive, and timeout must be positive.")
        if args.source in catalog:
            spec = dict(catalog[args.source])
        elif args.url and args.kind:
            spec = {"name": args.source, "kind": args.kind}
        else:
            raise ValueError(f"Unknown source {args.source!r}; use --list-sources to inspect the catalog.")
        if args.url:
            spec["url"] = args.url
        if args.kind:
            spec["kind"] = args.kind
        if args.dataset:
            spec["dataset"] = args.dataset
        if args.license is not None:
            spec["license"] = args.license
        if spec["kind"] == "huggingface" and not spec.get("dataset"):
            raise ValueError("Hugging Face sources need a dataset id; pass --dataset.")
        if spec["kind"] != "huggingface" and not spec.get("url"):
            raise ValueError("HTTP sources need a URL; pass --url.")
        if args.page_parameter:
            spec["page_parameter"] = args.page_parameter
        count = collect(
            args.source,
            spec,
            args.output,
            args.limit,
            args.split,
            args.pages,
            args.delay,
            args.retries,
            args.timeout,
            parse_params(args.param),
            args.graphql_query,
        )
        print(f"Added {count} new records to {args.output}")
        return 0
    except (OSError, ValueError, RuntimeError, HTTPError, URLError, ET.ParseError, json.JSONDecodeError) as exc:
        LOGGER.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
