"""CLI and orchestration for source collection and normalized raw storage."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
import sys
from datetime import datetime, timezone
from typing import Any, Iterator
from urllib.error import HTTPError, URLError
import xml.etree.ElementTree as ET

from ..processing.cleaner import clean_document
from ..processing.deduplicator import content_hash
from ..readers.dataset_reader import DatasetReader
from ..readers.file_reader import FileReader
from ..readers.schema_normalizer import normalize_document
from ..readers.validator import validate_document
from ..storage.raw_storage import RawStorage, load_documents, load_texts
from .api_collector import collect_api_records
from .web_crawler import HttpClient, crawl_site


LOGGER = logging.getLogger("data_engine.dataset_loader")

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


def http_records(
    spec: dict[str, Any],
    client: HttpClient,
    params: dict[str, str],
    pages: int,
    graphql_query: str | None = None,
) -> Iterator[dict[str, Any]]:
    if spec["kind"] in {"html", "sitemap"}:
        yield from crawl_site(
            str(spec["url"]),
            client,
            pages,
            sitemap=spec["kind"] == "sitemap",
        )
    else:
        yield from collect_api_records(spec, client, params, pages, graphql_query)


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
    spec.setdefault("id", source_id)
    collection_source = {
        "id": source_id,
        "name": spec.get("name", source_id),
        "url": spec.get("url", spec.get("dataset", "")),
        "license": spec.get("license", "unknown"),
        "collected_at": datetime.now(timezone.utc).isoformat(),
    }

    if spec["kind"] == "huggingface":
        records = DatasetReader().read(str(spec["dataset"]), split, limit, collection_source)
    elif spec["kind"] == "local":
        records = FileReader().read_file(Path(str(spec["path"])), collection_source)
    else:
        client = HttpClient(delay, retries, timeout)
        records = http_records(spec, client, params, pages, graphql_query)

    added = 0
    examined = 0
    with RawStorage(output) as storage:
        try:
            for record in records:
                if not isinstance(record, dict):
                    raise ValueError(f"Source {source_id!r} produced a non-object record.")
                if {"text", "source", "content", "statistics", "processing", "metadata", "schema_version"}.issubset(record):
                    document = record
                else:
                    document = normalize_document(record, collection_source)
                # Convert Document objects to dicts for cleaner
                if hasattr(document, 'as_dict'):
                    document = document.as_dict()
                elif not isinstance(document, dict):
                    document = dict(document)
                cleaned = clean_document(document)
                # Ensure required fields are present (in case cleaner didn't add them)
                if isinstance(cleaned, dict):
                    cleaned.setdefault("schema_version", "1.0.0")
                    cleaned.setdefault("document_id", "doc-" + str(hash(str(cleaned))))
                    cleaned.setdefault("source", {"source_id": "unknown", "source_name": "unknown", "source_type": "dataset", "source_url": "", "license": "unknown", "collected_at": ""})
                    cleaned.setdefault("content", {"title": None, "author": None, "language": None, "document_type": None, "topics": []})
                    cleaned.setdefault("statistics", {"word_count": None, "character_count": None, "paragraph_count": None})
                    cleaned.setdefault("processing", {"pipeline_version": "1.0.0", "processed_at": "", "extraction_method": "cleaner"})
                    cleaned.setdefault("metadata", {})
                    document = validate_document(cleaned)
                examined += 1
                if limit and examined > limit:
                    break
                if storage.add(document):
                    added += 1
                    print(f"Added doc: text={repr(document.get('text', ''))}")  # debug
            storage.commit()
            storage.export_jsonl()
        except Exception:
            LOGGER.exception("Collection failed for %s", source_id)
            raise
    LOGGER.info("Added %d new records; checked %d records.", added, examined)
    return added


def load_catalog(path: Path) -> dict[str, dict[str, Any]]:
    catalog = dict(BUILTIN_SOURCES)
    if path.exists():
        with path.open(encoding="utf-8") as stream:
            custom = json.load(stream)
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
    parser.add_argument("--source", help="Source id; use --list-sources to see choices.")
    parser.add_argument("--input-file", type=Path, help="Read a local file into the common document schema.")
    parser.add_argument("--list-sources", action="store_true", help="Print built-in and custom source ids.")
    parser.add_argument("--catalog", type=Path, default=Path(__file__).parents[2] / "sources.json")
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
        if args.input_file:
            if args.url or args.dataset or args.kind:
                raise ValueError("--input-file cannot be combined with --url, --dataset, or --kind.")
            source_id = args.source or "local-file"
            spec = {
                "id": source_id,
                "name": args.source or args.input_file.name,
                "kind": "local",
                "path": str(args.input_file),
                "url": str(args.input_file.resolve()),
                "license": args.license or "unknown",
            }
        else:
            source_id = args.source or ("custom" if args.url or args.kind or args.dataset else "tiny-stories")
            if source_id in catalog:
                spec = dict(catalog[source_id])
            elif args.kind and (args.url or args.dataset):
                spec = {"name": source_id, "kind": args.kind}
            else:
                raise ValueError(f"Unknown source {source_id!r}; use --list-sources to inspect the catalog.")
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
            source_id,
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


__all__ = [
    "BUILTIN_SOURCES",
    "collect",
    "content_hash",
    "http_records",
    "load_documents",
    "load_texts",
    "main",
]


if __name__ == "__main__":
    sys.exit(main())
