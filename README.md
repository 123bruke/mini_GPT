# GPT data collection

`download_dataset.py` collects text into `data/processed/train.jsonl`. Every
line has a normalized `text` field plus source, license, collection-time, and
record metadata. A neighboring SQLite file keeps the deduplication index, so
re-running a collection adds new records without duplicating existing text.

Run commands from this directory:                  

```powershell
python -m pip install -r requirements.txt
python download_dataset.py
python download_dataset.py --list-sources
python download_dataset.py --source fineweb --limit 1000
python download_dataset.py --source wikipedia --pages 10 --limit 500
python download_dataset.py --source bbc-news --output data/processed/news.jsonl
```

The default is a 5,000-record streaming sample from TinyStories. Hugging Face
datasets use their `train` split by default; change it with `--split`.
Training code can consume the corpus incrementally without loading it all into
memory:

```python
from pathlib import Path
from download_dataset import load_texts

for text in load_texts(Path("data/processed/train.jsonl")):
    # Pass text to your tokenizer or training batch builder.
    ...
```

## Data engine layout

The implementation is organized into independent, reusable components:

```text
data_engine/
  collectors/   web_crawler.py, api_collector.py, dataset_loader.py
  storage/      raw_storage.py
  readers/      base_reader.py, file_reader.py, format_detector.py,
                dataset_reader.py, text_extractor.py, metadata_extractor.py,
                schema_normalizer.py, validator.py, parsers/
  schemas/      document_schema.py
  processing/   cleaner.py, language_detector.py, quality_filter.py,
                deduplicator.py
```

`data_reader.py` remains as a compatibility facade; new code should import
from `data_engine`. The collector uses the same parser, normalizer, validator,
and storage modules as local-file reads.

## Shared data-reading pipeline

The reader detects the format, extracts text and available metadata,
normalizes each item, then validates it. Local files can be collected like
this:

```powershell
python download_dataset.py --input-file data\raw\articles.csv --license CC-BY-4.0
python download_dataset.py --input-file data\raw\page.html
```

| Component | Responsibility |
| --- | --- |
| `readers/file_reader.py` | Streams local TXT, JSONL, CSV, and Parquet files; reads other supported files. |
| `readers/format_detector.py` | Detects format from file extension, MIME type, and content signatures. |
| `readers/parsers/html_reader.py` | Extracts visible page text, title, author, date, license hints, and links. |
| `readers/parsers/` | Parses PDF, DOCX, JSON/JSONL, XML/RSS/Atom, CSV, Parquet, and plain text. |
| `readers/dataset_reader.py` | Streams Hugging Face dataset examples. |
| `readers/text_extractor.py` | Extracts normalized text, including HTML embedded in API fields. |
| `readers/metadata_extractor.py` | Preserves title, author, date, and license when available. |
| `readers/schema_normalizer.py` | Converts source records into one consistent document structure. |
| `readers/validator.py` | Rejects blank text, missing source fields, and invalid field types. |
| `storage/raw_storage.py` | Maintains the SQLite deduplication index and atomically exports JSONL. |
| `processing/` | Provides optional cleaning, language hints, quality checks, and deduplication. |

The local reader streams TXT lines, JSONL entries, CSV rows, and Parquet
batches. It also reads JSON, XML/RSS/Atom, HTML, PDF, DOCX, and WARC/WET. PDF
and Parquet need the optional packages listed below. Hugging Face datasets
are streamed through the same normalization and validation steps.

Each normalized JSONL document has `text`, `title`, `author`, `date`,
`license`, `source` (`id`, `name`, `url`, `collected_at`, and `license`), and
`metadata`. Missing author/date/title values are `null`; unknown license values
remain `"unknown"`. Invalid or empty documents raise an error instead of
silently entering the training corpus.

Python callers can use the same normalized format directly:

```python
from pathlib import Path
from data_engine.readers.file_reader import FileReader

for document in FileReader().read_file(Path("data/raw/articles.csv")):
    print(document["title"], document["text"])
```

## Other public APIs and files

Built-in HTTP sources support pagination, retries, per-host delays, and
incremental saving. API-specific search terms can be passed as repeated
`--param KEY=VALUE` options. For example:

```powershell
python download_dataset.py --source semantic-scholar --param query=transformers --pages 2
python download_dataset.py --source guardian --param q=climate --pages 2
python download_dataset.py --source common-crawl --param index=CC-MAIN-2025-30 --param url=example.org/* --pages 2
```

Set `GUARDIAN_API_KEY` before using the Guardian API. For a source not in the
built-in list, provide its public endpoint and protocol:

```powershell
python download_dataset.py --source my-feed --url https://example.org/feed.xml --kind rss
python download_dataset.py --source my-api --url https://example.org/api --kind json --param q=history
python download_dataset.py --source my-graphql --url https://example.org/graphql --kind graphql --graphql-query '{ hello }'
```

To save a custom source for repeated use, create `sources.json` next to the
script:

```json
{
  "my-source": {
    "name": "My public source",
    "kind": "json",
    "url": "https://example.org/api",
    "page_parameter": "page",
    "license": "unknown"
  }
}
```

Supported input formats include HTML, TXT, JSON/JSONL, XML/RSS/Atom, CSV,
PDF, DOCX, Parquet, and compressed WARC/WET. PDF input requires `pypdf`;
Parquet input requires `pyarrow`. Install those only when needed:

```powershell
python -m pip install pypdf
python -m pip install pyarrow
```

HTML crawling and sitemap collection follow `robots.txt`, stay on the original
host, and are bounded by `--pages`. The collector uses a one-second default
request delay and retries temporary server/network errors. Verify each
dataset's terms and licenses before training: unknown license metadata is
recorded as `unknown`, not assumed to be permissive. Respect API keys, service
terms, and content rights.
